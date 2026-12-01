# Phase A 融合 gate_stage：A3B 4K 验证

> **最终决策（2026-12-01）：不采用 gate_stage fusion。** 真实 A3B 的 prefill-KDA-layer 与 e2e-prefill 无稳定收益，且真实 4K 数值检查未达到预设阈值。此方案不进入默认路由，也不列为论文核心贡献；隔离代码和下述原始证据仅用于复现与负面消融。当前贡献主线是按 head 并行的简化 recurrence，以及 head 内共享 preparation、沿 value 维度多核并行。

## 结论

在原有双核 team W8 core 上融合 raw gate / beta 激活后，**真实 A3B layer1 的 raw-gate→core 配对边界为 1.240×**（三独立进程范围 1.191–1.289×）。但完整 C++ KDA operator 的收益显著收窄：真实 serving 中观察到 1.059×，离线完整 operator 重放为 1.026×。单层与 TTFT 的波动范围跨过 1.00×，目前不能声称稳定的 layer 或 e2e prefill 收益。

当前实现保留在隔离实验算子和 opt-in serving 插件中，没有切换默认路由。方案中相对未融合 core 的 output/state normalized RMS < 1e-5 的严格目标在真实 4K 上没有达到；具体误差和生成检查见下文。

## 实现边界

- 以冻结的 `cooperative_head.inc` 生成隔离算子 `kda_cache_fused_gate::prefill`。每个 (head, C32 chunk) 的 Phase A 直接读取 BF16/FP32 raw gate，做 bias、softplus/sigmoid、`alpha = exp(g)`，同时激活 raw beta 并将 32 个值放入 `Prepared`。Q/K 归一化、系数构造和后续 AMX 求解保持原 team W8 路径。
- 省掉独立 `gate_stage` 对整张 FP32 gate 的写回、读取和多趟 elementwise 遍历。4K、H32、D128 时该张量为 64 MiB。**serving 的预留工作区高水位没有因此降低**：后置 output norm 仍复用这些 FP32 缓冲。
- `kda_gate_core_ab` 提供 F0–F4 共用的单次 C++ 调用边界。另生成隔离的完整 `kda_graph_fused_e2e`，仅在 prefill 长度 >16 时选融合路径；短 prefill 与 decode 使用既有路径。
- 捕获真实 A3B 的 layer1、4096-token raw 投影和卷积输入；所有程序、构建和实验在 `amx-a3b-bench` Docker 内运行。64 个物理核绑核，实验时暂停 `amx-explore`；主机没有 CPU 隔离。

## 数值与输出

合成用例通过 13 组：BF16/FP32、非连续输入、normal/safe gate、极值、ragged/invalid slot、H32/L1024。真实 A3B 4K 上，F0 与 F1 的 output/state 逐位一致；F2/F3/F4 相互逐位一致。融合激活相对 PyTorch gate 公式：beta 逐位一致；alpha 最大绝对差 `1.19e-7`、normalized RMS `1.69e-8`。差异从 alpha 的 FP32 舍入开始，在长 recurrence 中遇到 BF16 量化边界：

| 检查边界 | output normalized RMS | output 最大绝对差 | 最终 KDA state normalized RMS |
| --- | ---: | ---: | ---: |
| raw-gate→core，F3 对 F1 | 1.17e-4 | 2.44e-4 | 2.23e-5 |
| 完整 C++ KDA operator，F3 对 F1 | 2.58e-4 | 4.88e-4 | 2.23e-5 |

完整 operator 的卷积 state 逐位一致。三次独立 A3B serving 中，4096-token 输入后各生成 32 token；两个未融合对照与融合候选的输出 ID 每次均完全一致，且每个请求实际执行一次 4096-token prefill 和 31 次 decode。上述数值误差小，但**不满足方案预设的 <1e-5 严格阈值**，因此本候选目前只用于研究 A/B。

## 局部配对性能

计时输入为真实 A3B post-conv Q/K/V、raw gate/beta；输出为 core output 与更新后的 state。F1a/F1b 是同一未融合 team W8 实现的 A/A 对照，按轮随机顺序测 F0–F4；每轮复位 state，复位不计时。每进程 20 轮，三进程独立启动；表中毫秒是进程中位数的中位数，加速比是进程内配对比值的几何平均。

| 路径 | 中位 ms | 与 F1 的关系 |
| --- | ---: | --- |
| F0：原 gate_stage + 单 owner | 9.272 | 包含 core 并行方式差异 |
| F1：原 gate_stage + 双核 team W8 | 7.593 | 1.00× |
| F2：融合 + 单 owner | 8.665 | F0/F2 为 1.044× |
| F3：融合 + 双核 team W8 | 6.353 | **F1/F3 为 1.240×** |
| F4：融合 + 双核复制准备 | 7.612 | 机制对照 |

F1/F3 的三个进程配对值为 1.243×、1.191×、1.289×。F1a/F1b 的进程中位比值为 0.950–1.115；逐轮绝对 A/A 偏差中位数约 11.5–15.0%。F0/F3 为 1.449×，但同时包含 team 并行收益，不能归因于 gate 融合。

使用真实完整 operator 参数、复位卷积/KDA state 的三进程离线重放（每进程 24 轮）：未融合 32.59 ms、融合 31.93 ms，配对 **1.026×**（1.020–1.038×）；逐轮绝对 A/A 偏差中位数 2.5–2.8%。离线 trace 的约 288 MB 输入与线上投影刚产生的输入缓存状态不同，所以离线绝对毫秒数不能代替 serving 毫秒数。

## A3B serving 七指标

模型为 Kimi-Linear-48B-A3B-Instruct，模型 revision `e1df551a447157d4658b573f9a695d57658590e9`，选 decoder layer1；B1、输入 4096 token、生成 32 token，关闭 radix cache。三次独立模型加载；每次两路径都先做一次同长度 4K 预热，再按候选首、中、末的顺序分别执行两个未融合对照和一个候选。layer 时间分别累计该请求的一次 prefill 与 31 次 decode。baseline 是同进程两个对照的均值；表中毫秒分别为跨进程中位数，收益为三进程配对比值的几何平均，因此不能直接用表中两列毫秒相除复算。

| 指标 | baseline ms | 融合 ms | 配对加速 | 进程范围 | 解释 |
| --- | ---: | ---: | ---: | ---: | --- |
| prefill-kernel | N/A | N/A | N/A | N/A | 固定口径只计 recurrence core；融合把 gate 移入其 Phase A，core-only 边界不再等价 |
| prefill-KDA-layer | 44.04 | 43.08 | 1.029× | 0.979–1.087× | 范围跨 1，未确认整层收益 |
| e2e-prefill | 1105.92 | 1093.96 | 1.003× | 0.968–1.027× | TTFT 基本持平 |
| decode-kernel | N/A | N/A | N/A | N/A | 本轮未单独采样；候选 decode 回退相同 core |
| decode-KDA-layer | 57.29 | 56.19 | 1.025× | 0.987–1.064× | decode 路径相同，差异不可归因于融合 |
| e2e-decode | 2594.01 | 2524.03 | 1.038× | 1.023–1.055× | decode 路径相同，差异不可归因于融合 |
| e2e-total | 3699.93 | 3617.99 | 1.027× | 1.021–1.034× | 主要随 decode 耗时变化，不能宣称融合造成 2.7% E2E 收益 |

补充的完整 C++ KDA operator 线上计时为 10.50→9.87 ms，配对 1.059×（1.014–1.105×）；其 A/A 进程范围为 0.946–1.060×，收益与噪声接近。整层 A/A 范围为 0.966–1.008×，TTFT A/A 为 0.995–1.046×。七指标口径见 `research/kda_system/METRIC_CONTRACT.md`。

## 复现与证据

- 方案来源：`research/kda_system/cache_tuning_20261111/INTRA_HEAD_PARALLEL_PROPOSAL_CN.md` 第 5 节。
- 编译：`build_fused.py` → `build_ab.py` → `build_fused_graph.py`，均在 Docker 内。融合 core 二进制 SHA256 `ca88ab90a4963d8a6bbb14e445308ea1d5d13cb307ecb51142b446026557ab3d`；完整 operator 二进制 SHA256 `a64ff7a04970d966616339d786d879dad30e18273f2351b1541552d916ee0a5a`。
- 验证与计时脚本：`validate_fused.py`、`capture_a3b.py`、`bench_raw_gate.py`、`bench_full_operator.py`、`serve_ab.py`、`aggregate.py`；主机脚本仅用于 Docker 编排和 pipeline lock。
- Docker image digest：`sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`。微基准与完整 operator 重放使用同一真实 trace，SHA256 `d8f1da08e7a139f2a63714458a9f71adbd090bee5757297e440271e14d0b9398`。所有原始配对轮次、亲和性、生成输出和 SHA 在同目录 `evidence/` 的 JSON。原始 4K trace 留在 AMX server `/workspace/reports/kda_system/cooperative_head_20261130/fused_gate_20261201/`，未提交到 Git。
