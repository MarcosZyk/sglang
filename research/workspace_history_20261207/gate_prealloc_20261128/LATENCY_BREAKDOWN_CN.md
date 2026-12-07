# v4 prefill：最新 KDA layer latency breakdown

## 口径

- **A3B**：真实 SGLang 服务中 decoder layer1；B1、1,286-token prefill，64 核；2 次 warmup、6 次正式 `EXTEND` trace。生成长度为 1，没有 decode forward 采样。
- **Kimi-K3**：真实模型权重的 dense layer0；B1、1,024-token prefill，H96/D128，64 核；单层 harness 在同一进程交错执行 v3/v4，下面的 v4 完整层为 5 次窗口。它不是 K3 serving。
- 时间为各窗口单独取中位数；占比为每窗口“该阶段/整层”后再取中位数，因此表中位数不能直接相加。时间边界与原始窗口见 [A3B trace](a3b_prefill_layer_v4/layer_trace.jsonl) 和 [K3 配对窗口](k3_layer_paired_v4.json)。宿主 CPU 不独占，本文是插桩诊断。

## A3B：真实服务 layer1

| 层级/阶段 | v4 中位数 | 配对占整层 | 当前状态 |
|---|---:|---:|---|
| **完整 KDA decoder layer** | **43.11 ms** | 100% | 6 轮范围 41.63–72.96 ms |
| **KDA attention** | **17.93 ms** | 41.6% | 含输入投影、统一 operator、输出投影 |
| ↳ 输入投影 | 3.39 ms | 8.0% | 第 4 轮 28.83 ms 离群 |
| ↳ 序列元数据准备 | 0.12 ms | 0.3% | operator 外 |
| ↳ **统一 KDA operator** | **12.58 ms** | **28.9%** | Python 侧包围 C++ 调用的 wall clock |
| 　 ↳ **短卷积** | **8.37 ms** | **19.3%** | 目前 operator 内最大阶段；约占 operator 66.7% |
| 　 ↳ gate / β | 0.44 ms | 1.0% | 约占 operator 3.4% |
| 　 ↳ recurrence core | 2.71 ms | 6.3% | 约占 operator 21.7% |
| 　 ↳ gated RMSNorm | 1.07 ms | 2.3% | 约占 operator 8.1% |
| 　 ↳ operator 准备与剩余 | 约 0.05 ms | 约 0.1% | 分段时钟基本覆盖 operator |
| ↳ 输出投影 | 1.35 ms | 3.1% | |
| ↳ attention 其余 | 0.07 ms | 0.2% | 一轮出现 4.62 ms 离群 |
| **MoE / FFN** | **25.16 ms** | **57.7%** | 本层最大总项，6 轮范围 24.28–26.10 ms |
| ↳ routed experts | 23.36 ms | 53.5% | MoE 的主要成本 |
| ↳ shared experts | 1.30 ms | 3.0% | |
| ↳ router / top-k | 0.14 / 0.14 ms | 约 0.3% / 0.3% | |
| ↳ MoE 其余 | 0.25 ms | 0.5% | |
| attention / FFN 边界合计 | 0.30 ms | 0.7% | prepare / finish |

四个目标 KDA 阶段（短卷积、gate/β、recurrence、gated RMSNorm）在同一窗口内先相加再取中位数为 **12.53 ms**，配对占整层 **28.8%**。目前 operator 的瓶颈已经从 gate/β 转为短卷积；recurrence core 只占整层约 **6.3%**。若只优化 core，即使极限消除其全部耗时，当前层级收益上限也只是约 6.3%，还没有计入同步和系统噪声。

相比 v3 的历史同形状诊断，gate/β 从 **7.68 → 0.44 ms**，operator wall 从 **26.14 → 12.58 ms**，完整层从 **59.41 → 43.11 ms**；MoE 中位数基本不变（24.86 → 25.16 ms）。v3/v4 是两个独立服务进程，没有配对 A/A，完整层变化不能作为正式收益结论。正式采样的 workspace 容量检查约 0.023 ms；首次 warmup 扩容预触页为 5.64 ms，在本层计时边界之外，但属于首次请求成本。

## Kimi-K3：真实权重 dense layer0

| 层级/阶段 | v4 中位数 | 配对占整层 | 当前状态 |
|---|---:|---:|---|
| **完整 dense layer** | **642.97 ms** | 100% | 5 轮范围 616.23–706.67 ms |
| **输入归一化和投影** | **126.66 ms** | 19.7% | operator 之前 |
| ↳ input RMSNorm | 12.95 ms | 2.0% | |
| ↳ Q/K/V 投影 | 82.58 ms | 13.0% | harness 中三个 `F.linear` |
| ↳ gate/β/norm-gate 投影 | 31.20 ms | 4.9% | |
| **统一 KDA operator** | **45.67 ms** | **7.2%** | |
| 　 ↳ **短卷积** | **29.83 ms** | **4.7%** | operator 内约 65.9% |
| 　 ↳ gate / β | 1.57 ms | 0.3% | operator 内约 3.5% |
| 　 ↳ recurrence core | 4.28 ms | 0.7% | operator 内约 9.4% |
| 　 ↳ gated RMSNorm | 5.23 ms | 0.8% | operator 内约 11.0% |
| 　 ↳ 准备与未归因 | 约 4.78 ms | 约 0.8% | 其中 operator wall 减五段 C++ 时钟中位数 4.71 ms |
| 输出投影 | 15.05 ms | 2.3% | 一轮 97.19 ms 离群 |
| **残差与 MLP** | **442.95 ms** | **67.7%** | 该 harness 的 PyTorch dense-layer 路径 |
| ↳ residual mixing | 33.89 ms | 5.3% | |
| ↳ post-attention norm | 17.05 ms | 2.4% | |
| ↳ MLP gate/up 投影 | 128.40 ms | 20.0% | |
| ↳ MLP activation | 237.87 ms | 35.9% | 多次 ATen 张量运算，是 harness 最大项 |
| ↳ MLP down 投影 | 26.84 ms | 4.1% | |
| ↳ 最终加法 | 0.50 ms | 0.1% | |

四个目标 KDA 阶段的逐轮合计中位数 **40.86 ms**，配对占完整层 **6.5%**。K3 的 gate/β 在 v3/v4 同进程完整层交错窗口中从 **33.38 → 1.57 ms**，operator 从 **81.97 → 45.67 ms**；完整层从 **669.18 → 642.97 ms**，五对几何平均比 **1.029×**，范围 0.958–1.086×，其中两对无改善。K3 的 MLP activation 是当前 harness 的实现成本，不能据此断言生产 serving 的瓶颈。operator 内仍有约 4.71 ms 未归因时间，若继续优化该边界需进一步插桩，不应直接称为数据拷贝。

## 当前判断

A3B 实际服务层当前的主要耗时是 **MoE routed experts 23.36 ms** 和 **KDA 短卷积 8.37 ms**；gate/β 已降至 0.44 ms，不再是阻碍 KDA graph 的显著项。K3 单层中，统一 KDA operator 约占 7.2%，完整层被该 harness 的投影与残差/MLP 主导。两种形状下 recurrence core 都没有因 v4 改动而加速。若要进一步判断 layer 或 E2E 正式收益，需要另做无阶段插桩的七指标配对实验；本报告只用于定位当前实现。

v4 的 10 个 prefill 校验用例与真实 K3 v3/v4 operator 的输出、卷积状态、KDA 状态均逐位通过；A3B 六次输出 token 哈希与 v3 一致。版本与完整验证凭据见 [v4 总报告](REPORT_CN.md)。
