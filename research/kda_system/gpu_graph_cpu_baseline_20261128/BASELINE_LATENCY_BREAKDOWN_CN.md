# GPU 数据流 CPU baseline：prefill latency breakdown

> 本页保留 2026-11-28 09:56 的原始 profile 快照。此后核实 K3 MLP 的 BF16 矩阵乘已用 AMX，但 gate/up 两次投影的组织低效，现已在 forward 前合并并预打包。**下表 K3 的 586.39 ms 不代表修正后实现**；最新完整层为 472.72 ms，见 [MoE / MLP AMX 路径审计](../amx_moe_mlp_audit_20261128/AMX_MOE_MLP_AUDIT_CN.md)。两次完整层采样不是配对收益实验。

## 计时口径

- **A3B**：真实 SGLang 服务中的 KDA decoder layer1，B1、1,286-token prefill、64 核。2 次 warmup 后 6 次正式 `EXTEND` trace，每次输出 1 个 token，因此正式窗口没有 decode forward。
- **Kimi-K3**：真实权重的 dense decoder layer0，B1、1,024-token prefill、H96/D128、64 核。单层 harness 的 2 次 warmup 后 7 次完整层窗口；它不是 K3 serving。另有 7 次独立的冻结 core 内部阶段采样。
- 实现固定为 `kda_gpu_graph_baseline`，recurrence 调用冻结的 GPU-flow C64 port。所有程序在 Docker `amx-a3b-bench` 内执行；镜像 digest `sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`。A3B 模型 revision `e1df551a447157d4658b573f9a695d57658590e9`，K3 revision `f831ab66814297da540d832a5235f8e904f29d06`。
- 每行的毫秒数是该阶段跨窗口中位数；占比先在每个窗口计算“阶段 / 完整层”再取中位数。各行不能直接相加。共享宿主不独占，插桩窗口是实现定位数据，不是配对收益实验。

## 七指标状态

| 指标 | A3B baseline 绝对耗时 | K3 baseline 绝对耗时 |
|---|---:|---:|
| prefill-kernel（GPU-flow KDA core） | **4.87 ms** | **12.66 ms** |
| prefill-KDA-layer（完整 decoder layer） | **39.25 ms** | **586.39 ms** |
| e2e-prefill | N/A：本轮未测请求 TTFT | N/A：单层 harness |
| decode-kernel | N/A：正式窗口无 decode | N/A：未采样 |
| decode-KDA-layer | N/A：正式窗口无 decode | N/A：未采样 |
| e2e-decode | N/A：未采样 | N/A：单层 harness |
| e2e-total | N/A：未按无插桩 E2E 口径采样 | N/A：单层 harness |

这里的 prefill-kernel 是**整个 GPU-flow KDA core** 的 wall clock，包含 Q/K normalization、gate prefix、系数与 inverse、state update 和 readout；不含短卷积、外层 gate/β 准备、gated RMSNorm 与投影。

## A3B：真实服务 layer1

| 层级 / 阶段 | 中位数 | 占完整层 |
|---|---:|---:|
| **完整 KDA decoder layer** | **39.25 ms** | **100%** |
| **KDA attention** | **11.68 ms** | **29.9%** |
| ↳ 输入投影 | 3.37 ms | 8.6% |
| ↳ 序列元数据 | 0.13 ms | 0.3% |
| ↳ **统一 KDA operator** | **7.15 ms** | **17.5%** |
| 　 ↳ 短卷积 + SiLU/BF16 写出 | 1.06 ms | 2.7% |
| 　 ↳ gate / β 准备 | 0.41 ms | 1.0% |
| 　 ↳ **GPU-flow KDA core** | **4.87 ms** | **11.8%** |
| 　 ↳ gated RMSNorm | 0.82 ms | 1.6% |
| 　 ↳ 准备与未归因 | 约 0.05 ms | 约 0.1% |
| ↳ 输出投影 | 1.02 ms | 2.4% |
| **MoE / FFN** | **26.87 ms** | **69.4%** |
| ↳ routed experts | 25.23 ms | 65.1% |
| ↳ shared experts | 1.14 ms | 2.8% |
| attention / FFN 边界 | 0.31 ms | 0.8% |

四个 operator 目标阶段逐轮相加后，中位数 **7.10 ms**，配对占完整层 **17.4%**。GPU-flow core 占 operator 的逐轮中位数约 **67.2%**。完整层 6 轮范围 **38.42–69.11 ms**；第 2、5 轮的输入投影分别为 30.80、26.31 ms，短卷积也同时升至约 3.5 ms。MoE 则保持约 26.7–27.5 ms。六次输出均为 token `1008`，每次选定层只调用一次统一 operator。

## Kimi-K3：真实权重 dense layer0

| 层级 / 阶段 | 中位数 | 占完整层 |
|---|---:|---:|
| **完整 dense layer** | **586.39 ms** | **100%** |
| **输入归一化与投影** | **97.02 ms** | **16.5%** |
| ↳ Q/K/V 投影 | 70.34 ms | 11.5% |
| ↳ gate / β / norm-gate 投影 | 29.50 ms | 4.8% |
| **统一 KDA operator** | **32.00 ms** | **5.5%** |
| 　 ↳ 短卷积 + SiLU/BF16 写出 | 7.76 ms | 1.3% |
| 　 ↳ gate / β 准备 | 1.47 ms | 0.2% |
| 　 ↳ **GPU-flow KDA core** | **12.66 ms** | **2.2%** |
| 　 ↳ gated RMSNorm | 3.69 ms | 0.6% |
| 　 ↳ 准备与未归因 | 约 5.03 ms | 约 0.9% |
| 输出投影 | 19.75 ms | 3.4% |
| **残差与 MLP** | **441.32 ms** | **75.3%** |
| ↳ MLP gate/up 投影 | 130.61 ms | 22.3% |
| ↳ MLP activation | 235.67 ms | 39.6% |

四个 operator 目标阶段逐轮合计中位数 **26.35 ms**，配对占完整层 **4.6%**。完整层 7 轮范围 **541.57–631.27 ms**。约 5 ms 的 operator 未归因时间只表示计时边界差，不能未经测量称为数据拷贝。MLP activation 是当前 PyTorch 单层 harness 的实现成本，不能外推为 K3 serving 瓶颈。完整层对独立 oracle 的 normalized RMS error 为 **0.00405**。

### K3 core 内部：独立诊断

下面另用 `kda_gpu_port_v5.forward(profiling=True)` 对同一 K3 训练层输入做 7 次 **core-only** 采样，core wall 中位数 **10.01 ms**。它与上面的完整层窗口不是同一批时钟，不能把内部阶段毫秒数直接塞进 12.66 ms 的完整层 core 时钟。

| 冻结 GPU-flow core 阶段 | 中位数 | 占该次 core wall |
|---|---:|---:|
| Q normalization | 0.29 ms | 2.7% |
| K normalization | 0.31 ms | 2.5% |
| gate chunk prefix | 0.42 ms | 3.9% |
| diagonal coefficients | 1.81 ms | 17.7% |
| inter coefficients + full inverse | 1.69 ms | 16.7% |
| U/Z 与 weighted-key recompute | 1.36 ms | 13.0% |
| state update | 1.71 ms | 17.1% |
| independent readout | 1.97 ms | 20.1% |
| 未归因 / API 边界 | 0.24 ms | 2.5% |

## 原始凭据与解释限度

原始窗口：[A3B trace](evidence/a3b_prefill_layer_profile_20261128T095629Z/layer_trace.jsonl)、[A3B 运行状态](evidence/a3b_prefill_layer_profile_20261128T095629Z/status.json)、[K3 完整层窗口](evidence/k3_prefill_layer_profile_20261128T095623Z.json)、[K3 core 阶段窗口](evidence/k3_core_phase_profile_20261128T095913Z.json)。baseline C++ 二进制 SHA256 `9d456b2f5c474d2cd87c98796571a0802717b8686dead5e57566bebc5ed96c30`，冻结 core 源码 SHA256 `ebf196a798a209f595c90fcf8fb9bfa380408c1e8d407ea3eb71f19be574af67`。

本报告只刻画 baseline 的绝对耗时分布。此前 optimized v5 与本轮不属于同进程配对 A/A，不能由两份中位数计算或宣称正式加速比。
