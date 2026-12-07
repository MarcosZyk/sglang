# MoE / MLP 的 CPU AMX 路径审计（2026-11-28）

## 结论

- **A3B 真实 serving 的 MoE 确实走 SGLang 的 AMX CPU 路径。** 在选中的 KDA layer1、6 次正式 prefill trace 中，每次都进入一次 `UnquantizedFusedMoEMethod.forward_cpu`；routed expert 模块的 `use_intel_amx_backend` 为 true，BF16 专家权重形状为 `[256,2048,2304]` 和 `[256,2304,1024]`。shared expert 的 gate/up、down 以及 router 投影的 AMX 标志也为 true。SGLang 源码在这个分支调用 `torch.ops.sgl_kernel.fused_experts_cpu`。
- **K3 单层 harness 的 MLP 矩阵乘原本也用了 AMX，但 gate/up 的调用组织不够高效。** 真实权重的 BF16 `F.linear` 由 oneDNN 派发到 `brg_matmul:avx10_1_512_amx`；原先 gate、up 两次投影后拼接。现在在 forward 前将两块权重合并并调用 SGLang `convert_weight_packed` 一次，forward 中用一次 `weight_packed_linear`。down 投影继续用 oneDNN AMX，因为同形状实测它比 SGLang packed 路径快。
- **SiTU activation 不属于 AMX 矩阵乘。** K3 harness 仍以 PyTorch FP32 逐元素运算实现它，最新完整层采样约 236.61 ms。DeepSeek-V3 的 SiLU shared-expert CPU kernel 不能直接替代 K3 的 SiTU 算法；这个耗时不能解释为“MLP 没用 AMX”。

## 与 SGLang DeepSeek-V3 CPU 实现对照

| 部分 | SGLang DeepSeek-V3 路径 | 当前 A3B / K3 路径 | 审计结果 |
|---|---|---|---|
| routed MoE | `DeepseekV2MoE` 经 `get_moe_impl_class` 创建 `FusedMoE`；未量化 BF16 时 `UnquantizedFusedMoEMethod` 在 CPU+AMX 下预打包 W13/W2 并调用 `fused_experts_cpu`。FP8 权重则由 `Fp8MoEMethod.forward_cpu` 调用同一个 op 的 `FP8_W8A16` 模式。 | A3B 的 `KimiMoE` 通过同一个 factory、未量化 BF16 method 与 CPU op 执行。 | 真实 serving trace 确认 AMX 标志和 `forward_cpu` 调用；共享 CPU 执行设施，但不能把 BF16 A3B 与 FP8 DeepSeek-V3 视为同一个精度实验。 |
| shared expert | DeepSeek-V3 在保留独立 shared expert 的 CPU 分支中可调用 `shared_expert_cpu`；是否保留独立 expert 由模型构建时的融合决策决定。 | A3B 使用 `KimiMLP`（即 `LlamaMLP`），gate/up 与 down 分别由预打包的 `weight_packed_linear` 执行。 | 两者计算组织有差异，但 A3B 的两个投影实测都已选中 AMX；shared expert 约 1.15 ms，并非当前 MoE 耗时大头。 |
| dense MLP | DeepSeek-V3 `DeepseekV2MLP` 使用 `MergedColumnParallelLinear` 合并 gate/up，再执行激活与 down；CPU BF16 linear 后加载处理会预打包权重。 | A3B dense 层使用同一线性层基础设施；K3 是独立单层 harness，原先 gate/up 是两次 BF16 `F.linear`，现已改为一次 SGLang 预打包合并投影。 | K3 原实现已用 AMX，但未采用合并投影；已修正。K3 的 SiTU 与 DeepSeek-V3 的 SiLU 不同。 |

关键源码（容器内 SGLang 0.5.22）：`sglang/srt/models/kimi_linear.py:77,124`，`models/deepseek_v2.py:621,708,1409`，`layers/moe/ep_moe/layer.py:354`，`layers/quantization/unquant.py:491,778,1198`，`layers/quantization/fp8.py:2976`，`layers/amx_utils.py:84`。当前 serving 使用 `--device cpu --attention-backend intel_amx --dtype bfloat16 --tp 1`；**仅有 attention backend 参数不能证明 MoE 使用 AMX**，因此本审计另检查了专家模块状态和 CPU MoE 调用。

## 运行证据与修正效果

环境为 Docker `amx-a3b-bench`，64 个绑定 CPU worker，PyTorch `2.14.0+cpu`，SGLang `0.5.22`。主机 `torch.cpu._is_amx_tile_supported()` 和 SGLang `cpu_has_amx_support()` 均为 true。

| 测量 | 原路径 | 当前路径 | 说明 |
|---|---:|---:|---|
| K3 gate/up，1024 token，单独同进程对照 | 131.10 ms | 57.97 ms | 5 次各取中位数；两路径 BF16 输出 normalized RMS 差 `3.56e-5`。packed 权重只在 forward 前转换一次。 |
| K3 down，1024 token，单独同进程对照 | 23.63 ms | 32.73 ms | 左列为 oneDNN `F.linear`，右列为 packed；当前实现保留左列。 |
| K3 完整层诊断快照：gate/up | 130.61 ms | 54.43 ms | 旧/新两次独立完整层 profile，不是配对收益实验。 |
| K3 完整层诊断快照：总耗时 | 586.39 ms | 472.72 ms | 旧/新两次独立完整层 profile，不能据此宣称正式 1.24× 层收益。新输出对训练层 oracle 的 normalized RMS error 为 `0.00405`。 |
| A3B 真实 serving MoE | — | 24.66 ms | 6 次 prefill 中位数：routed 23.02 ms，shared 1.15 ms。此次只增加了插桩，没有改 A3B MoE 实现；不是收益数字。 |

A3B 与 K3 是不同模型、不同执行环境：A3B 是真实服务中的 MoE layer1；K3 是单层 dense layer0 harness。K3 的 gate/up 对照同时改变了投影合并与权重预打包，不能将 2.26× 单独归因于其中一项。这项修正是使外围 MLP 使用合理 CPU baseline 的工程工作，不是 KDA core redesign contribution。K3 修正后的激活仍为 FP32 SiTU，完整层数据不得外推为 K3 serving 或 E2E 收益。本次没有产生 prefill-kernel、e2e-prefill、decode-kernel、decode-KDA-layer、e2e-decode、e2e-total 的新配对收益结论。

## 可复查文件

- [A3B serving 状态](evidence/a3b_status.json) 与 [逐次 trace](evidence/a3b_layer_trace.jsonl)：六次正式 prefill 均有 `moe_cpu_calls=1`，AMX 标志全为 true。
- [K3 修正后完整层 profile](evidence/k3_prefill_layer_profile.json)：含阶段窗口、来源 SHA 与 oracle 误差。
- [K3 packed/普通投影同进程对照脚本](../amx_mlp_path_audit_20261128.py)。
- [K3 单层实现](../complete_layer_impl.py) 与 [完整层采样脚本](../gpu_graph_cpu_baseline_20261128/profile_k3_prefill_layer.py)。
