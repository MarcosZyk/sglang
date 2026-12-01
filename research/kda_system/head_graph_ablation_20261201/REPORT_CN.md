# A3B KDA 计算图：最新 latency breakdown 与两级 ablation（2026-12-01）

## 结论

- 在 8K 输入的真实 A3B serving 中，GPU-flow CPU baseline → head owner → head 内双核 team 的 **prefill-kernel** 配对加速分别为 **2.203×、1.188×、合计 2.617×**。对应 **e2e-prefill** 为 **1.066×、1.049×、合计 1.118×**；**e2e-total** 合计 1.059×。
- 4K 的 prefill-KDA-layer 配对加速为 G→O **1.124×**、O→T **1.036×**、G→T **1.164×**，该项 A/A 最大 4.8%。8K layer 的两级归因受一次 core 外尖峰影响，A/A 达 18.9%，只能作为方向性结果。
- 最终方案的 8K 选定层 prefill 中，recurrent core 降到约 **12.0%**，MoE/FFN 约 **51.1%**，输入投影约 **16.6%**。decode 的 team 路径沿用 head owner core，没有设计上的额外 decode 收益；decode kernel 与 layer 的 A/A 也未全部过门槛。

## 实验设置与计时

模型为 Kimi-Linear-48B-A3B-Instruct（revision `e1df551a447157d4658b573f9a695d57658590e9`），SGLang CPU，batch 1，选定 decoder layer 1（KDA 有 32 heads，head/value 维均为 128），64 个绑定物理核。负载为 4096 或 8192 个输入 token、生成 32 token；8K 请求在当前 serving 配置中实际执行 **两次 4096-token EXTEND**，随后两种长度均执行 31 次 DECODE。关闭 radix cache，生成温度 0，忽略 EOS。所有程序和测量在 `amx-a3b-bench` Docker 内执行，镜像 digest `sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`；测量期间暂停 `amx-explore`，结束后恢复。主机未提供 CPU 隔离。

三条路径在同一 C++ KDA operator 内切换 recurrent graph；G 额外生成该图必需的 gate prefix：

1. **G：GPU-flow CPU baseline V7**。C64 GPU 数据流移植，保留块级并行、prefix、完整块逆等转换。
2. **O：AMX head owner**。C32，每个 request/head 由一个 core 持有 state 链，使用简化 recurrence 与 AVX-512 Q/K 归一化。
3. **T：head 内双核 team**。在 O 的图上，C32、`pv=2`、team W8；准备阶段共享只读数据，value 行和 state 分给两个 core。短 prefill 与 decode 回退 O。

三条路径共用相同的短卷积、gate/β 激活、gated RMSNorm、输入/输出投影、MoE workspace、activation pool 和真实 SGLang serving。融合 gate_stage 的实验未纳入。

每种长度做 **3 次独立模型加载**；每次加载中三条路径各运行 2 次 32-token 主请求，采用旋转加镜像顺序。每个进程先取同一路径两次的均值，展示的毫秒数是三进程均值的中位数；加速比是各进程配对比值的几何平均，括号为三进程最小–最大范围。每路径每长度共 **6 个主请求**。表中 e2e-prefill 是 TTFT，e2e-decode 是同一请求完成时间减 TTFT，e2e-total 是整个请求；kernel 和 layer 分别累计该请求选定层的实际 forward。主请求只开启选定层的 C++ 五阶段时钟与 layer wall 计时；更细的 Python 诊断另用每进程每路径一次请求采样，未混入主表。完整口径见 [七指标约定](../METRIC_CONTRACT.md)。

## 七指标：8K 输入，32-token 输出

| 指标 | GPU-flow G (ms) | Head owner O (ms) | 双核 team T (ms) | G→O | O→T | G→T |
|---|---:|---:|---:|---:|---:|---:|
| prefill-kernel | 27.35 | 12.46 | 10.50 | 2.203× (2.172–2.260) | 1.188× (1.183–1.196) | 2.617× (2.573–2.675) |
| prefill-KDA-layer | 101.14 | 93.74 | 86.79 | 1.066× (1.000–1.129) | 1.093× (1.048–1.154) | 1.166× (1.155–1.183) |
| e2e-prefill | 2871.29 | 2717.61 | 2574.71 | 1.066× (1.053–1.074) | 1.049× (1.045–1.055) | 1.118× (1.112–1.123) |
| decode-kernel | 1.52 | 1.46 | 1.50 | 1.055× (1.026–1.077) | 0.995× (0.975–1.028) | 1.049× (1.000–1.091) |
| decode-KDA-layer | 54.76 | 55.97 | 56.65 | 0.986× (0.972–1.008) | 1.003× (0.981–1.019) | 0.989× (0.953–1.026) |
| e2e-decode | 2345.71 | 2351.26 | 2345.57 | 1.000× (0.994–1.009) | 0.996× (0.979–1.006) | 0.996× (0.988–1.000) |
| e2e-total | 5264.99 | 5070.57 | 4945.69 | 1.035× (1.033–1.038) | 1.023× (1.019–1.026) | 1.059× (1.053–1.065) |

## 七指标：4K 输入，32-token 输出

| 指标 | GPU-flow G (ms) | Head owner O (ms) | 双核 team T (ms) | G→O | O→T | G→T |
|---|---:|---:|---:|---:|---:|---:|
| prefill-kernel | 13.84 | 6.14 | 5.36 | 2.202× (2.140–2.269) | 1.186× (1.141–1.242) | 2.612× (2.509–2.670) |
| prefill-KDA-layer | 51.24 | 45.17 | 43.72 | 1.124× (1.114–1.136) | 1.036× (1.017–1.057) | 1.164× (1.151–1.186) |
| e2e-prefill | 1263.93 | 1155.51 | 1093.09 | 1.098× (1.088–1.107) | 1.056× (1.049–1.063) | 1.159× (1.153–1.169) |
| decode-kernel | 1.51 | 1.48 | 1.46 | 1.089× (1.010–1.148) | 1.005× (0.994–1.013) | 1.094× (1.023–1.140) |
| decode-KDA-layer | 53.01 | 54.45 | 54.68 | 0.997× (0.961–1.025) | 0.997× (0.984–1.011) | 0.993× (0.957–1.036) |
| e2e-decode | 2251.84 | 2296.02 | 2365.10 | 0.989× (0.972–1.005) | 0.991× (0.971–1.004) | 0.980× (0.944–1.009) |
| e2e-total | 3515.78 | 3439.84 | 3452.82 | 1.025× (1.014–1.038) | 1.012× (0.996–1.020) | 1.037× (1.010–1.059) |

## A/A 与结论边界

以下为同一进程、同一路径两次主请求的绝对差除以其均值，再对三个进程和三条路径取最大值。项目预设的正式门槛为 **5%**。

| 指标 | 4K 最大 A/A | 8K 最大 A/A |
|---|---:|---:|
| prefill-kernel | 12.1% | 2.9% |
| prefill-KDA-layer | 4.8% | 18.9% |
| e2e-prefill | 1.0% | 4.0% |
| decode-kernel | 26.1% | 11.1% |
| decode-KDA-layer | 17.2% | 6.9% |
| e2e-decode | 4.2% | 3.7% |
| e2e-total | 2.8% | 3.0% |

8K prefill-kernel、4K prefill-KDA-layer、两种长度的 e2e-prefill 和 e2e-total 均通过 A/A 门槛。4K prefill-kernel 有 12.1% A/A，虽然两级加速在三进程同向，仍只作方向性结果。8K prefill-KDA-layer 有 18.9% A/A：seed 0 的 O 第一次 8K 请求，第一段 4K layer 为 **65.38 ms**，同请求第二段为 **45.25 ms**；两段 recurrence 分别为 **6.40/6.22 ms**，尖峰在 core 外。它同时压低 G→O、抬高 O→T 的 layer 分段比值，不能把表中的 1.093× 解释为稳定的 team layer 收益。decode-kernel 与 decode-KDA-layer 的 A/A 超门槛；不据此宣称 decode 加速。team 的 decode 算法路径与 O 相同，decode 和 total 中的非 prefill 差异也不能归因于 head 内并行。

## 8K prefill 选定层的细分耗时

下表来自独立的详细诊断请求，每条路径每个进程一次。毫秒是三次独立模型加载的中位数，T 百分比是逐进程占比的中位数；独立中位数不要求严格相加等于合计。这里的诊断额外插桩投影、MoE 和 layer 边界，因此不用这张表直接计算正式加速比。

| 选定 layer 1，8K prefill 两次 4K 合计 | G (ms) | O (ms) | T (ms) | T 占 layer |
|---|---:|---:|---:|---:|
| 输入投影 | 14.09 | 14.54 | 14.50 | 16.6% |
| 短卷积 | 5.17 | 5.30 | 5.20 | 5.9% |
| gate / β | 1.86 | 1.81 | 1.81 | 2.1% |
| recurrent core | 27.77 | 12.46 | 10.46 | 12.0% |
| gated RMSNorm | 2.78 | 3.96 | 2.93 | 3.3% |
| 输出投影 | 5.17 | 6.75 | 6.08 | 7.0% |
| MoE / FFN | 42.70 | 44.89 | 44.69 | 51.1% |
| 边界与其它 | 1.80 | 1.65 | 1.67 | 1.9% |
| **layer 合计** | **101.29** | **91.50** | **87.51** | **100%** |

MoE/FFN 的 T 中位约 44.69 ms，其中 routed experts 38.37 ms、shared experts 4.85 ms，router projection 与 top-k 合计约 0.87 ms。core 从 G 的 27.77 ms 降到 T 的 10.46 ms，释放了约 17 ms/选定层/8K；随着核心瓶颈消失，MoE 和投影成为主要占比。

同一详细诊断的 31 次 decode 累计中，T 的选定层约 55.95 ms，其中 recurrence 1.61 ms（约 3%）、MoE/FFN 22.36 ms、输入投影 9.99 ms。decode core 已很小，因而不预期双核 prefill 方案带来可见的 decode layer 收益。

## 正确性、复现与材料

三进程共 **36 个主请求、18 个详细诊断请求**；同长度的 G/O/T 在每个进程中 32/32 生成 token IDs 完全一致。选定层的调用记录核对了 4K 一次、8K 两次 prefill，以及每请求 31 次 decode。实验所用完整图二进制 SHA256 `1db1c93f2919ac13cb96f590b774f7504691e7e3b759ea87485eb5483e51f5ea`，GPU-flow、AMX owner、team core 的依赖哈希见 [汇总 JSON](summary.json)。实验源、模型 revision、镜像、绑定 CPU、请求原始时钟与输出 IDs 见 [seed 0](evidence/seed0_status.json)、[seed 1](evidence/seed1_status.json)、[seed 2](evidence/seed2_status.json) 及同目录的 `seed*_trace.jsonl`。复现入口为 [run_host.sh](run_host.sh)，聚合脚本为 [aggregate.py](aggregate.py)。主机原始报告位于 `/home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research/reports/kda_system/head_graph_ablation_20261201/`。
