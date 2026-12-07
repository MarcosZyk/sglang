# A3B 输入投影、MoE 与 KDA backend graph 审计（2026-11-27）

## 结论与研究边界

A3B layer 1 的主输入投影、输出投影和 MoE 已命中 SGLang 的 CPU 优化路径；没有逐专家 PyTorch fallback。唯一没有显式预打包 AMX 权重的输入投影是第二级 forget/gate `fused_fg_b_proj`，其实现是 BF16 `aten::bmm`。按真实前驱投影和真实 stride 做的三进程对照表明，它在 1048-token prefill tail 和 4-token decode 上比测试的两个双 linear 替代实现更快；4096-token 上预打包双 linear 仅为该子算子节省约 1.3 ms。当前保留 `bmm`，不以不稳定的孤立算子计时改动共同 baseline。

论文要讨论的自然 KDA **backend graph** 边界是 `RadixLinearAttention.forward`，含短卷积、KDA 输入准备、recurrence core 和 backend 状态/输出衔接。输入投影在 `KimiDeltaAttention.forward` 中、位于此边界之前；输出 gated norm/投影位于边界之后；MoE 位于 `KimiDecoderLayer.forward` 的 FFN 侧。完整 decoder layer 是另一层更大的边界。短卷积是这个 backend graph 的必要运算和共同高效工程 baseline；不把它单列为论文算法贡献。

当前两个 serving arm 共享投影、MoE、短卷积、gate 准备和 backend 衔接，主要只替换 recurrence core。因此，现有结果能支持 **AMX-aware recurrence core 的收益**，还不能直接证明「GPU 与 CPU 必须采用不同结构的完整 execution graph」。后者需要在上述完整边界，对具体的生产者、消费者、物化与调度边做同输入/状态的配对消融。

## 对应负载的正式七指标

冻结 A3B `M_B4_equal`、decoder layer 1，4 个请求各 1,286 输入 token/128 输出 token。下表来自三次独立模型加载、无分项插桩的 `a3b_common_conv_warm_v4`；两臂共享最新短卷积。baseline/candidate 毫秒数分别是跨进程中位数，配对 GM 在每进程按 reference A/B 均值除以 candidate 后计算，故不可直接用表中两列相除重构。

| 指标 | baseline ms | candidate ms | 配对 GM | 三进程比值范围 |
|---|---:|---:|---:|---:|
| prefill-kernel | 19.72 | 8.12 | 2.219× | 1.887–2.474× |
| prefill-KDA-layer | 267.08 | 264.69 | 1.028× | 1.009–1.064× |
| e2e-prefill | 5804.21 | 6027.71 | 0.985× | 0.943–1.053× |
| decode-kernel | 10.34 | 8.99 | 1.173× | 1.093–1.217× |
| decode-KDA-layer | 350.04 | 321.08 | 1.089× | 1.077–1.097× |
| e2e-decode | 10298.99 | 8796.45 | 1.139× | 1.079–1.185× |
| e2e-total | 15956.06 | 14824.15 | 1.078× | 1.070–1.088× |

其中三项 E2E 与 MoE 路径都可能受候选生成 token 差异影响，不能将它们的整段收益直接归给 KDA graph。B4 单负载也不能代替五种完整合格负载的总体七指标；总表见 `ENGINEERING.md`。以下 graph 分项来自另一次一进程三轮插桩诊断。

## 实际执行路径

```mermaid
flowchart LR
    P["输入投影：packed linear + f/g bmm"]
    subgraph B["RadixLinearAttention.forward：目标 backend graph"]
      C["短卷积：FP32 权重 / AVX-512"]
      G["KDA 输入准备"]
      K["KDA recurrence core"]
      H["状态 / 输出衔接"]
      C --> K
      G --> K
      K --> H
    end
    P -->|QKV| C
    P -->|raw gate, β| G
    H --> O["输出 gated norm + packed o_proj"]
    O --> M["decoder FFN / MoE：CPU TopK + fused experts"]
```

卷积输出与 gate/β 准备在数学上是汇入 core 的两条生产者边；目前 CPU 代码的实际调用顺序仍是先卷积、再准备、再 core。上图用于标明数据依赖和边界，不代表已测得并行执行。

审计在 `amx-a3b-bench` Docker 内加载训练好的 A3B 模型，取冻结 `M_B4_equal` 的 reference A、core-only 和 reference B，每臂各检查一次 4096-token prefill 与 4-token decode。机器可读证据：`results/a3b_kernel_path_audit_v1/kernel_ops.jsonl`。以下是实际 CPU 路径；Python 模块名里的 Triton 字样不能代替 dispatch 证据。

| 位置 | 参数与实现 | 实际算子 | 判断 |
|---|---|---|---|
| 主 QKV/β/f/g-A 输入投影 | BF16 `[12576,2304]`，AMX 预打包标志为 true | `sgl_kernel::weight_packed_linear` | 合适的预打包 CPU linear |
| f/g-B 二级投影 | BF16 `[2,4096,128]`；输入 `[2,T,128]`、stride `(128,12576,1)` | `aten::bmm` | 无显式预打包；形状对照后保留 |
| KDA 输出投影 | BF16 `[2304,4096]`，AMX 预打包 | `sgl_kernel::weight_packed_linear` | 合适的 CPU linear |
| MoE gate、shared experts 的 gate/up/down | BF16，相关 linear 的 AMX 标志为 true | `sgl_kernel::weight_packed_linear` | 合适的预打包 CPU linear |
| MoE TopK | grouped biased routing | `sgl_kernel::biased_grouped_topk_cpu` | CPU 专用 TopK |
| MoE 256 routed experts | BF16 `w13[256,2048,2304]`、`w2[256,2304,1024]`，AMX 标志为 true | `sgl_kernel::fused_experts_cpu` | fused CPU MoE，无逐专家 fallback |

`FusedMoE` 的 `runner_backend=TRITON` 是模块配置字段。实际 CPU 分支在 `UnquantizedFusedMoEMethod.forward_cpu` 调用 `fused_experts_cpu`；operator trace 在三个 arm 的 prefill/decode 都捕获到它。以上证明走了正确的优化路径，并不等价于证明该算子已达到硬件上限。SGLang 源码对应 `models/kimi_linear.py`、`layers/linear.py`、`layers/quantization/unquant.py` 和 `layers/moe/topk.py`。

## 二级投影的真实布局复测

`KimiDeltaAttention.forward_qkvbfg_fused` 将主投影的末尾 256 通道切出、reshape/transpose 后交给 `ColumnParallelBatchedLinear.forward`。首先做的孤立 v3 测试发现 1048-token 时钟强烈依赖候选调用顺序，因此不拿它作选择依据。v4 在**每一次**计时前先调用真实的 `sgl_kernel::weight_packed_linear` 主投影，再从其输出构造 stride `(128,12576,1)` 的输入；只计第二级投影。三次独立 Docker 进程，每进程每形状 24 次交错测量，BF16 输出与 `bmm` 对照。

| 第二级投影形状 | `bmm` 中位 ms | 两个 `torch.mm`、直接返回两张量 ms | 两个 packed linear、直接返回两张量 ms |
|---:|---:|---:|---:|
| T=4096 | 19.866 | 19.948 | 18.576 |
| T=1048 | 0.419 | 0.499 | 0.683 |
| T=4 | 0.170 | 0.298 | 0.273 |

表中各值是三个进程各自中位数的中位数，源数据在 `results/projection_bmm_audit_v4_r{0,1,2}.json`；所有比较包含候选必要的输入 contiguous 转换，预打包成本不在计时区间。T=4096 的 packed 方案比 `bmm` 快约 1.29 ms；在该 B4 请求组的 327.79 ms 插桩 prefill layer 里，即使全数兑现，上限也约为 0.4%。T=1048 和 decode T=4 则是当前 `bmm` 更快。输入/权重是合成 BF16，但形状、stride 与前驱投影调用一致；这不是训练模型 serving 的替换收益。T=4 packed 输出最大绝对误差为 0.00098；其余形状的候选输出逐项一致。

## 完整 KDA backend graph 的当前时钟

冻结 `M_B4_equal` 的同一 Docker 模型进程做三轮 reference A / core-only / reference B 交错插桩。组内实际是 2 次 prefill forward（4096+1048 token）和 127 次 decode forward（每次 4 token）。每个数是 layer 1 在整个请求组的**累计 wall-clock**。四段互斥分项合为 `RadixLinearAttention.forward`，`backend residual` 含状态/输出衔接、view、元数据及未单独包裹的开销，不把输出 norm/投影算进去。

| Phase 与 graph 分项 | baseline ms | baseline graph 占比 | core-only ms |
|---|---:|---:|---:|
| prefill：短卷积 | 51.43 | 41.7% | 51.15 |
| prefill：KDA gate/β 与 metadata 准备 | 41.18 | 33.4% | 44.29 |
| prefill：recurrence core | 19.68 | 15.9% | 10.90 |
| prefill：backend residual | 11.18 | 9.1% | 12.08 |
| **prefill：完整 backend graph** | **123.47** | **100%** | **118.43** |
| decode：短卷积 | 21.72 | 34.1% | 22.45 |
| decode：KDA gate/β 与 metadata 准备 | 17.57 | 27.6% | 17.22 |
| decode：recurrence core | 10.48 | 16.5% | 9.01 |
| decode：backend residual | 13.86 | 21.8% | 13.85 |
| **decode：完整 backend graph** | **63.63** | **100%** | **62.53** |

| 嵌套边界 | prefill baseline→candidate ms；配对 GM | decode baseline→candidate ms；配对 GM |
|---|---:|---:|
| KDA backend graph | 123.47→118.43；1.043× | 63.63→62.53；1.017× |
| KDA attention module，含输入/输出投影 | 219.48→215.77；1.017× | 171.34→172.15；0.995× |
| Decoder layer 1，含 MoE | 327.79→322.28；1.017× | 360.47→328.32；1.098× |

这里的配对 GM 是各轮 `(reference_A+reference_B)/2 ÷ candidate` 的几何平均，不应由展示的平均毫秒数直接相除。Prefill graph 的三轮 A/B 差异为 1.64%、4.29%、2.10%，与观察到的 graph 收益同一量级。Decode layer 的 32.15 ms 变化中，MoE routed experts 约差 30.07 ms；candidate 只有 6/12 个请求与 reference 的完整输出序列一致，因此不能把整层变化归因给 core。插桩计时只用于定位，不替代既有无分项插桩的七指标 serving 主结果。来源：`results/a3b_layer1_profile_v1/analysis.json` 与 `PROFILE_REVIEW_CN.md`。

## 对 graph 论文主张的约束和下一组实验

用互斥分项写出当前边界成本：

`T_backend = T_conv + T_prepare + T_core + T_residual`。

在这个固定共同卷积的实验中，prefill core 从 19.68 降到 10.90 ms，但它只占原 backend graph 的 15.9%；gate/β 准备占 33.4%。因此 core 约 1.8× 不可能自动变成 backend graph、layer 或 E2E 的同等收益。旧的 actual-softplus owned-storage 研究曾在单独的一进程模型实验中显著减少 preparation/物化时钟；它**没有进入当前共同卷积七指标实验**，不能把两项跨实验数字相乘。该结果指出值得检验的生产者/消费者边，而不是已验证的完整 graph 收益。

要支持「GPU 与 AMX CPU 应采用不同 execution graph」，下一组对照应在**相同 CPU、相同训练模型输入及初始状态**上执行：共同高效投影、MoE 和短卷积；将 `GPU-inspired CPU graph`、仅 gate/β 存储与物化优化、仅 AMX recurrence/packing 优化、两者合并做预先指定的 ablation。至少要在 graph 边界直接计时，并检查输出和最终状态、实际 dispatch、reference A/B、prefill/decode 几何；再按固定七指标向 layer/E2E 外推。沿用已有 A3B/K3 层和 serving 负载，不增加新负载类型。

设计点必须指出 AMX/CPU 机制：BF16 tile 与 FP32 state 的数据表示、短卷积 FP32 AVX-512 路径、gate 临时张量的写读、chunk 生产与 AMX operand packing、worker 临界负载。对这些机制分别建立字节/计算/同步成本模型，并用可获得的实际计数和配对时钟验证；不能仅凭算子慢或 GPU/CPU 架构名称推出根因。GPU 实现本来就在某些 kernel 内融合 gate，不能把当前 unfused PyTorch CPU gate 当作 GPU graph 的真实代表。最终论文应展示哪条执行边在 AMX 上该合并、变更表示或改变调度，以及其完整 backend graph 和七指标收益。
