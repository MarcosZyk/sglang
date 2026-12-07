# KDA backend graph 的数据生命期与每核工作范围（2026-11-28）

## 边界与已有实现

目标边界是 A3B 的 `RadixLinearAttention.forward`：短卷积、gate/β 准备、recurrence core、backend 状态与输出衔接。输入/输出投影、输出 gated norm 和 MoE 在边界外。现有两种 core 臂共用投影、短卷积、gate 准备与 MoE；卷积仍按训练权重 FP32、四点逐通道乘加，以 AVX-512 跑，不能为使用 AMX 而擅自降权重精度。

实际 prefill 数据流：

1. 输入投影给 BF16 token-major `mixed_qkv`。直接卷积写完整 FP32 `[T,12288]`，做 SiLU，再转 BF16 `[T,12288]`；卷积状态原位更新。
2. 卷积结果的 transpose、Q/K/V split、unflatten 都是 view。这里没有额外的三份 Q/K/V 拷贝。
3. raw gate 从投影得到 BF16；旧准备在 FP32 cast、bias、softplus 和缩放间构造多份完整张量。单份 owned-storage 方案保持操作顺序和 bitwise 结果，但仍对完整 FP32 gate 做多轮读写。β `[T,H]`、int32 metadata 相对 gate 很小。
4. core 从 BF16 Q/K/V view 与完整 FP32 log-gate 读取，更新 `[slot,H,V,K]` FP32 state，并返回新分配的 BF16 输出。normal decode 的 `_track_mamba_state_decode` 在 track mask 为 None 时直接返回，不能把整个 backend residual 称作 state copy。

对应源码在本目录 `sources/direct_short_conv.cpp`、`sources/sglang_runtime_v2.py`、`sources/kda_cache.cpp`；SGLang 的后端实际路径和投影/MoE dispatch 核对见 `../GRAPH_KERNEL_AUDIT_20261127.md`。

## 实际 workload 与容量估计

A3B 为 H=32、Dk=Dv=128，AMX 长 prefill 用 C=32。B4_equal 不是单次 5,144-token forward：实际先执行 4,096 tokens，append 长度 `[1286,1286,1286,238]`，随后一条请求续写 1,048 tokens，已有 prefix 238。第一段有 128 个 `(request,head)` owner，第二段只有 32 个；B1 的 1,286-token prefill 也只有 32 个。64 个 CPU worker 下，直接把所有生产者绑到 head owner，会让后一种几何在生产阶段最多只有一半 worker 有任务。Decode B4 有 128 个 owner，但每个只处理一 token，调度/交接成本需要单独计入。

每 head 的 FP32 recurrent state 为 **64 KiB**。C32 canonical 路径按源码静态数组长度计算的 scratch 约 **170.5 KiB/worker**；一个 chunk 的 BF16 QKV **24 KiB**、FP32 gate **16 KiB**、BF16 输出 **8 KiB**。合计约 **282.5 KiB**，低于本机每核 **2 MiB L2**（sysfs `cpu8/cache/index2/size`）。这是容量可行性估计，不是 L2 hit-rate 测量，也不包含其它同时驻留的数据或冲突失效。

完整 B4_equal cohort 的卷积 FP32 raw 约 **241.1 MiB**，BF16 QKV 约 **120.6 MiB**，最终 FP32 gate 约 **80.4 MiB**。若一个经过验证的 producer→owner 实现能在局部消费 BF16 QKV 和 FP32 gate，最多可省这两份全局张量各一次写与读，约 **401.9 MiB** 数据搬运。若还直接生成卷积的 BF16 结果，可进一步避免 FP32 raw 的约 **482.3 MiB** 写读。但这些是字节上界，未扣除 halo 重算、转置/packing、cache 命中、并行度损失和数值一致性成本，不能换算为已实现的加速。

## 分阶段与局部 owner 的比较式

当前结构近似为

```
T_stage = T_conv(token-parallel) + T_gate(flat-parallel)
        + T_core(request/head owner) + T_boundary
```

候选局部结构的关键路径须按**每个实际 forward**估计：

```
T_owner = T_dispatch + max_p Σ_{j∈A_p}
          [T_conv_chunk(j)+T_gate_chunk(j)+T_core_chunk(j)]
        + T_halo/repack + T_join + T_output
```

其中 `j=(request,head)`，同一 j 的 chunk 必须保持因果顺序，`A_p` 是 worker p 的 owner 集合。候选只有在节省的物化/交接时间超过重复计算、不同 stride 访存、失去 token 级并行以及额外同步时才获益。B4 第一段可让 128 个 owner 覆盖 64 核；其 96 个 41-chunk 重任务使未拆分 head 的理论 makespan 至少 82 chunks，当前连续分配也达到 82。B1 与 B4 续写只有 32 个 owner，适合保留 token-parallel 卷积/准备，再把 head 交给 core。历史 value-row/窗口拆分因 workspace、dispatch 和 barrier 成本未成为默认方案，见 `sources/FLOW_EXECUTION_DESIGN.md`。

Decode 的下一种候选是把 W4 FP32 卷积、gate/β 与 SIMD 递推按 `(request,head)` 一次派发。其潜在收益主要来自少一次算子交接、避免小 QKV 张量物化；这需要逐位或预定容差的卷积输出、状态、模型输出校验。GPU 已有 packed decode 融合，所以仅“融合”本身不能自动当作 AMX 学术贡献。

## 当前可接受与待验证项

- **可接受的共同工程：**长 prefill 的单份 FP32 gate 存储已通过 BF16 全模式和模型 warmup bitwise 检查；短 decode 的同一方案在 B1/B4 诊断中有负收益，故后续配对实验采用 shape/phase guard。它修复 CPU adapter 的全尺寸临时张量生命期，不归为 GPU→AMX graph 论文贡献；GPU 原实现本已在 kernel 内融合 gate 激活。
- **保留隔离原型：**单独融合 SiLU+BF16 cast 在 T4096 的合成后处理仅 1.037×，T1048 为 0.432×，T4096 随机 FP32 输入有 38/50,331,648 个 BF16 结果与 PyTorch 不同。未替换实际卷积。
- **尚未实现：**卷积→core 的 chunk-local QKV、在 owner 内生成 gate、decode 四项合并。以上字节与 L2 估计只支持提出有 guard 的实验，不是性能结论。
