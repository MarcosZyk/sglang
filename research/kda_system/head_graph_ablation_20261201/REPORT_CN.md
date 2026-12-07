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

## 口径核对：为什么此前 O→T 约 1.4×，本次 serving 为 1.19×

此前报告中的 4K **1.474×** 来自训练后 A3B layer0 trace 上连续重复调用的**独立 recurrent core**：O 4.805 ms、T 3.261 ms；该实验的 A/A 超过 5%，原报告已标为探索性结果。本次正式七指标中的 **1.186×（4K）/1.188×（8K）** 来自真实 serving 选定 layer 1 的 prefill-kernel。8K 请求实际上由两次 4K EXTEND 组成。二者不是相同执行环境下的两个估计值，不能将 1.474× 填入 serving 表格。

使用本次 serving 图所依赖的**相同 owner/team 二进制**（SHA256 分别为 `cd612374…`/`d6eebe27…`），另做三进程、每进程 30 轮顺序随机的 4K 对照。下表 O 采用与集成路径对应的 mode7；毫秒为三进程各自中位数的范围，加速为各进程配对中位比的范围，不能与正式 serving 指标合并：

| 4K 测量条件 | O (ms) | T (ms) | O→T |
|---|---:|---:|---:|
| 真实 layer1 输入，独立 core 连续调用，Q/K/V 连续 | 4.62–4.67 | 3.16–3.21 | 1.42–1.47× |
| 同一输入，改为真实 operator 的交错 Q/K/V 行步长 | 4.63–4.70 | 3.17–3.33 | 1.38–1.48× |
| 交错输入，每次 core 调用前空档 20 ms，OpenMP PASSIVE | 5.63–5.67 | 4.17–4.33 | 1.29–1.34× |
| 真实 layer1 输入，运行完整 C++ KDA graph 后读取 core 阶段时钟 | 5.72–6.07 | 4.42–4.50 | 1.29–1.39× |
| 真实 A3B serving，8K 请求内两次 4K，合计 | 12.46 | 10.50 | **1.188×** |

独立调用的真实输入、mode7/mode8 与交错布局都仍能复现约 1.4×，所以它们不能单独解释下降。20 ms 空档和完整 graph 均使两条路径变慢，并使 T 相对 O 损失更多；这说明调用前的执行状态对双核方案影响较大。把空档实验改成 OpenMP ACTIVE 后，O→T 为 1.21–1.24×，**没有恢复 1.4×**。目前尚未把剩余从约 1.3× 到 serving 1.19× 的差距单因素归因于线程唤醒、缓存、频率或其它层间计算；也不能把空档实验等同于真实 serving 的因果机制。正式收益仍以本报告的配对 serving 数据为准。

追加排查把可疑因素进一步缩小。用 **SGLang 的实际线程绑定方式**运行独立 core，O→T 为 1.53–1.56×；在同一绑定下，每次调用前写入 **1 GiB**（超过机器 504 MiB L3）驱逐缓冲，仍为 1.55–1.56×。再改为每次调用前**读取并求和 1 GiB 缓冲**，O/T 均显著变慢，但配对 O→T 仍为 1.40–1.52×（三进程），没有降到 serving 的 1.19×。这些单因素对照未复现下降，不能据此把它直接归因于绑定方式或单纯的 LLC 容量效应。完整 graph 前加 20 ms 空档为 1.25–1.37×，也没有稳定复现 serving 的 1.19×。这些对照源自 [reconcile_ratio 原始记录](evidence/reconcile_ratio/)；辅助脚本 `reconcile_sgl_binding.py`、`reconcile_sgl_cachecold.py`、`reconcile_sgl_cache_read.py`、`reconcile_full_graph_idle.py` 在本目录。

进一步在**真实 A3B serving 进程、选定 layer1 的输入投影之后**，对同一份 post-convolution layer1 数据紧挨着调用 O/T，并交替顺序。8 次调用中，O 处于首位时为 6.51–7.79 ms、处于第二位时为 4.78–5.01 ms；T 处于首位时为 4.90–5.50 ms、处于第二位时为 3.83–5.23 ms。两条路径均存在显著的首调用惩罚；随后真实 graph 的主请求 core 时钟约为 O 5.58–5.92 ms、T 4.50–4.72 ms。这轮预热探针改变了请求的运行状态，**不能覆盖正式 serving 1.19× 数据**，但证实了真实进程中调用顺序会改变核内延迟。证据见 [in-serving probe](evidence/inserving_probe/)；仅测试 4K、一个模型加载。

为定位这项惩罚，在同一 team 二进制的 worker 插桩入口上对比 20 ms 间隔调用与紧接重复调用：三进程中，team 调用包络分别为 **4.50–4.95 / 3.46–3.61 ms**。变慢的约 0.92–1.11 ms 落在最大 worker loop 内，包络减去该 loop 的部分仅增加约 0.14–0.17 ms；64 worker 的 consume 时间总和也升高。因而不能简单称为一次 OpenMP 启动/唤醒开销，计算与局部同步期间的 worker 服务时间本身在变长。300 次调用控制的进程 CPU 服务时间也从连续调用约 191 ms/次增至间隔调用 242–257 ms/次；对应 [worker 与 PMU 收据](evidence/reconcile_ratio/) 不能单独区分频率、缓存层级、AMX 执行状态和调度，系统范围 PMU 还包含间隔时段。

**当前可确认的近端原因**是：旧的连续独立调用让双核 team 处于有利的热执行状态；真实 model forward 中，使用 64 worker 且有局部同步的 T 路径比只分配 32 个 head 任务的 O 路径受到更大的服务时间惩罚。真实布局、二进制版本、绑核方式及上述 LLC 驱逐控制均未单独复现下降。剩余差距尚不能严谨归因到某一个 AMX CPU 硬件事件；论文不能把「线程唤醒」「降频」或「cache miss」单独写成已证实结论。

三进程的独立算子与 graph 复核均通过输出及最终 state 一致性检查。原始记录见 [reconcile_ratio](evidence/reconcile_ratio/)；脚本为 `reconcile_ratio.py`、`reconcile_layout.py`、`reconcile_idle.py`、`reconcile_idle_active.py`、`reconcile_full_graph.py`，源文件在本目录。

作为方法学复核，另做了每次独立模型加载**固定只执行 O 或 T**的 8K serving 测试：三组配对 prefill-kernel 为 1.184×、1.173×、1.191×，几何平均 **1.183×**，与本报告同进程按请求切换的 1.188× 一致。故请求间切换实现不能解释约 1.4× 到 1.19× 的差距。该固定实现复核的 prefill-kernel 最大 A/A 为 9.7%，只作方法学交叉验证；完整七指标、输出一致性和原始 trace 见 [固定实现复核](SINGLE_ARM_RECHECK_CN.md)。

## 正确性、复现与材料

三进程共 **36 个主请求、18 个详细诊断请求**；同长度的 G/O/T 在每个进程中 32/32 生成 token IDs 完全一致。选定层的调用记录核对了 4K 一次、8K 两次 prefill，以及每请求 31 次 decode。实验所用完整图二进制 SHA256 `1db1c93f2919ac13cb96f590b774f7504691e7e3b759ea87485eb5483e51f5ea`，GPU-flow、AMX owner、team core 的依赖哈希见 [汇总 JSON](summary.json)。实验源、模型 revision、镜像、绑定 CPU、请求原始时钟与输出 IDs 见 [seed 0](evidence/seed0_status.json)、[seed 1](evidence/seed1_status.json)、[seed 2](evidence/seed2_status.json) 及同目录的 `seed*_trace.jsonl`。复现入口为 [run_host.sh](run_host.sh)，聚合脚本为 [aggregate.py](aggregate.py)。主机原始报告位于 `/home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research/reports/kda_system/head_graph_ablation_20261201/`。

## 追加复核：value-only 与共享 preparation 的实际增量

在同一个新 graph 二进制上补了固定实现的 O、value-only（双核各自重复 preparation）、T（双核共享 preparation，W8）三路径 8K serving 对照。三进程配对的 **prefill-kernel** 为 O→value-only **1.204×**、value-only→T **0.999×**、O→T **1.203×**；A/T 三组比值为 1.001/0.996/1.001×。这轮数据表明 value 维度并行已拿到几乎全部 O→T 的 kernel 收益，旧独立 core 的约 1.17× 共享 preparation 增量未在真实 serving 复现。最大 prefill-kernel A/A 为 15.1%，仍未满足论文正式门槛；layer 和 e2e 有更大非 core 波动，不能归因到 preparation。七指标、正确性与原始数据见 [固定实现三路径复核](value_only_serving_20261201/REPORT_CN.md)。 随后针对自旋同步的 worker 与 W8/W16 对照发现：空 barrier 17 次仅约 2.5 µs，但 T 的 critical worker 在真实计算中累计等待约 0.7 ms/4K；W16 没有稳定收益。等待主要暴露两核工作时间不均，不能等同于原子自旋指令开销。详见[同步诊断](sync_diagnosis_20261201/SYNC_DIAGNOSIS_CN.md)。
