# A3B 输入/输出投影与 FFN 的 L2 cache 审计（2026-11-29）

## 判断

**实现明确考虑了这台机器每核 2 MiB L2 的容量，但尚不能说已经针对 A3B 充分调优。** SGLang CPU GEMM/MoE 源码使用固定的 1 MiB 权重工作集预算（2 MiB 的 50%），以 BF16 权重块大小决定内层一次保留的 N 块数；当前机器的 L2 容量与此假设一致。输入、输出投影的块尺寸合理。MoE 的分块也遵守这个容量上限，但每个 routed expert 的全部权重为 13.5 MiB，256 个 expert 总共 3.375 GiB；在 1024-token、top-8 prefill 下，平均每个 expert 只有 32 个 token，恰好约一个 M=32 块，因此跨 M 块的权重重用通常有限。现有二维线程划分与 L2 容量公式没有按实际路由分布和这台机器的带宽进行配对验证。源码的 MoE 注释仍将 BLOCK_M/BLOCK_N 调优列为 TODO。

这是**源码、模型几何与既有插桩的审计**，没有新跑 A/B 变体，不宣称新的加速比或 L2 miss 数字。

## 环境与既有测量

- CPU：Intel Xeon 6982P-C；每物理核 L2 2048 KiB，L3 504 MiB。所用 64 个 worker 绑定到 64 个不同的物理核；同核超线程共享 L2，但这组 worker 没有使用对应的超线程。共享机器上仍可能有其他进程争用。
- Docker 镜像：`sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`；SGLang 0.5.22、PyTorch 2.14.0+cpu；A3B revision `e1df551a447157d4658b573f9a695d57658590e9`。
- 先前真实 SGLang serving 诊断：batch 1、1024-token EXTEND、layer1、2 次预热 + 6 次测量。独立中位数：prefill-kernel（recurrence）3.80 ms；prefill-KDA-layer 32.00 ms；输入投影 2.92 ms、输出投影 0.84 ms、MoE 21.88 ms（routed 20.75 ms）。其余五项七指标在本次单层审计中为 N/A。这些是插桩绝对耗时，不是配对收益。

## 实际执行路径与容量计算

A3B 是 BF16、TP=1、无量化。SGLang `KimiDeltaAttention` 在 layer1 将 Q/K/V、beta、f_a/g_a 合并为一个投影；f_b/g_b 使用 batched matmul；输出经 `RowParallelLinear`。MoE 的 routed experts 由 `UnquantizedFusedMoEMethod.forward_cpu` 调用 `sgl_kernel.fused_experts_cpu`；既有 trace 六次都命中这个 CPU AMX 分支。线性权重在加载后预打包为 VNNI 布局，主输入投影和输出投影走 `weight_packed_linear`。

| 阶段 | BF16 权重几何 | 全部权重 | 单个权重工作块 | 固定 1 MiB 预算可容纳 |
| --- | --- | ---: | ---: | ---: |
| 输入 fused QKV/β/f_a/g_a | [12576, 2304] | 55.27 MiB | 32×2304×2 B = 144 KiB | 7 块，1008 KiB |
| 输入 f_b/g_b `torch.bmm` | 2×[4096, 128] | 2 MiB | 由 oneDNN 决定 | SGLang 无显式 L2 块数 |
| 输出投影 | [2304, 4096] | 18 MiB | 32×4096×2 B = 256 KiB | 4 块，1024 KiB |
| routed MoE gate/up，每 expert | [2048, 2304] | 9 MiB | 两个 32×2304 BF16 块 = 288 KiB | 3 组，864 KiB |
| routed MoE down，每 expert | [2304, 1024] | 4.5 MiB | 32×1024×2 B = 64 KiB | 16 块，1024 KiB |

`common.h` 中 `block_size_m()=block_size_n()=32`，`get_cache_blocks()` 用 `(2048*1024/2)/(chunk_size*sizeof(T))` 得到上述块数；`loop_2d()` 的顺序是「N 块组 → M 块 →组内 N 块」，以便多个 token 块重用同一组权重。它与当前 **2 MiB/核** 的容量吻合；剩余约 1 MiB 留给输入、输出和临时数据。主输入和输出投影都按这个循环执行，1024-token prefill 足以提供多个 M 块供权重重用。

f_b/g_b 的代码是 `torch.bmm`，并非 SGLang 的 `weight_packed_linear`。在**同一 Docker、同一 [2,1024,128]×[2,128,4096] BF16 几何**做的 oneDNN verbose 检查显示 `brg_matmul:avx10_1_512_amx`；这验证该形状走 AMX，但不等于实测了其 L2 miss 或最佳 blocking。

## 仍需验证的部分

1. **MoE 的 expert 粒度。** top-8 × 1024 token = 8192 次 expert 分配，256 个 expert 的平均负载仅 32 token。MoE 排序后按 M=32 分块，但 `parallel_2d` 又同时沿 M 和 N 分线程；一个 expert 的 N 块可能由多个核处理。固定 1 MiB L2 预算保证单线程权重块不会过大，却不能保证输入 gather、expert 权重或跨线程工作分配得到最优重用。
2. **L2 预算是硬编码且按权重计算。** 它匹配本机名义容量，未根据不同算子的输入/输出、线程竞争、路由稀疏度动态调整；MoE 源码明确写有“tune BLOCK_M and BLOCK_N (BLOCK_N * K fit L2)”的 TODO。
3. **缺少因果性能证据。** 现有 profile 只有投影总耗时和 MoE 总耗时；没有输入主投影与 f_b/g_b 的分项、MoE 两次 GEMM 分项、每 expert token 分布、L2 miss/DRAM 流量，也没有同模型加载下改变分块与线程映射的 A/A + 配对 A/B。因此不能把 20.75 ms routed MoE 直接归因于 L2，更不能说改 tile 一定能加速。

优先验证路径：在选中 A3B layer1 内记录输入两个投影与 MoE 两次 GEMM 的分项及 expert token 分布；用硬件计数器测 L2 miss/内存流量；只对 MoE 的 M/N 块与线程分配做隔离的配对实验，保持权重、输出和 KDA operator 不变。当前主优化目标仍是 KDA operator，外围投影/MoE 的工作用于判断 baseline 是否合理和解释层级收益。

## 可复查来源

- 既有六次原始记录：`gpu_graph_cpu_baseline_20261128/evidence/a3b_prefill_layer_profile_20261128T111619Z/status.json`、`layer_trace.jsonl`。
- 容器内源码：`/opt/.venv/lib/python3.12/site-packages/sglang/kernels/aot/csrc/cpu/common.h:289,342,364`（SHA256 `65384338e96d0c596a92ee17fc28ea51ee0e8c3b8832742327a7c2f0362b0783`），`gemm.cpp:449,621`（`82f2fb0b47e7d70247f83d4eb461dc804530706e2b6f629160b04cb6df175dca`），`moe.cpp:24,398,874`（`a9c441a5d96ff44fb3e8230e5ead983b6a665ff8a2766808319fbfa39b8c27f1`）。
- Python 分派：`sglang/srt/models/kimi_linear.py:260,475`，`sglang/srt/layers/linear.py:1896,1946`，`sglang/srt/layers/quantization/unquant.py:491,1198`。
