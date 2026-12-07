# KDA 在 AMX CPU 上的论文命题：证据与边界（2026-11-28）

## 判断

可以把“GPU 数据流直接迁移到 CPU 会给 KDA 带来可消除的执行成本”作为研究问题；目前不能写成“KDA recurrence 已成为整层 prefill 的主要瓶颈，AMX redesign 已使耗时占比恢复到 GPU 水平”的已验证结论。KDA 的算术量占比小也不能推出运行时间占比必然小：存储生命期、操作数打包、每核 cache、任务归属与同步都进入实际成本。

目前最准确的主张是：对保留 SGLang/FLA 阶段结构的、已经做完普通 CPU 适配并调参的 GPU-flow CPU port，AMX recurrence redesign 在相同短卷积与 gate 策略下有稳定的 kernel 级收益；完整 KDA graph 与整层的传导较小且受其它阶段、生成路径和测量波动影响。四段 graph 的联合重设计仍是待验证假设。

这里的 CPU port 只代表所固定的 SGLang/FLA 数据流。FlashKDA 的 GPU K2 本身已经融合状态递推与读出，不能把“GPU 实现一律分阶段”作为论点。没有同模型、同边界的 GPU 设备 profile，因此也不能宣称 CPU 已恢复 GPU 的耗时比例；CPU 与 GPU 上投影/MoE 相对 KDA 的速度本来可能不同。

## 公平对照与七指标

正式实验复用 M_B1、M_B4_equal 两种已有 A3B serving 负载。三次独立 Docker 模型加载，共 30 个主 cohort；各进程都有 reference A/B 包夹、同形状预热，所有主比较的 forward 几何一致。双方共用最新 FP32 权重 W4 短卷积；M_B1 prefill 用原 gate 准备，M_B4_equal prefill 用单份 owned gate，decode 均用原准备。对照仅更换 recurrence core。所有相同 core、不同 gate 策略的生成输出一致；不同 core 的生成输出不完全一致。

比值是每进程 A/B 均值对 candidate 的配对比值，再取几何平均。毫秒是跨进程中位数；layer/kernel 是整个请求组的累计时钟，E2E 是请求中位数，不能把两种毫秒直接相除做 Amdahl 归因。

| Metric | M_B1 port→AMX | M_B4_equal port→AMX |
|---|---:|---:|
| prefill-kernel | 4.487→2.322 ms；1.782× | 18.753→7.747 ms；2.224× |
| prefill-KDA-layer | 57.817→55.260 ms；1.048× | 251.741→228.085 ms；1.040× |
| e2e-prefill | 1414.012→1370.045 ms；1.031× | 5258.081→5350.649 ms；1.013× |
| decode-kernel | 6.396→5.675 ms；1.048× | 10.292→8.742 ms；1.195× |
| decode-KDA-layer | 206.930→206.482 ms；0.984× | 348.479→326.797 ms；1.079× |
| e2e-decode | 9134.600→9418.976 ms；0.991× | 10314.092→9270.913 ms；1.094× |
| e2e-total | 10545.788→10789.022 ms；0.997× | 15294.647→14542.394 ms；1.067× |

prefill-KDA-layer 的 B1 A/B 相对差异为 4.0%–15.2%，B4 为 0.3%–10.7%；约 4%–5% 的层级收益应连同这个波动报告。B4 e2e-prefill 的进程比值范围为 0.983–1.034×，不足以称稳定端到端 prefill 收益。B4 的 decode-KDA-layer 与 e2e-decode 观察值较好，但 AMX 只在 6/12 个请求上与 port 生成完全相同的 token 序列；B1 是 0/3。后续 MoE/调度路径可能改变，因此不能把这些整层或 E2E 数字全部归因于 recurrence。

## 四段 graph 中的时间在哪里

同一个 M_B4_equal 负载的单模型进程插桩诊断给出了互斥的 graph 分项。它与上面的正式无分项插桩实验不同，不能拼接绝对毫秒。

| 诊断臂 | prefill backend graph | prefill 完整 layer 1 | graph 占 layer | recurrence 占 layer |
|---|---:|---:|---:|---:|
| 原 gate + GPU-flow core | 115.61 ms | 265.11 ms | 43.6% | 6.3% |
| owned gate + GPU-flow core | 80.71 ms | 233.38 ms | 34.6% | 7.4% |
| owned gate + AMX core | 74.25 ms | 229.46 ms | 32.4% | 3.4% |

原 gate→owned gate 大幅减少完整 FP32 gate 临时张量的生命期，属于共同 baseline 工程，不能计作 AMX 学术贡献。短卷积保持训练权重 FP32，AVX-512 实现也是必要的高效 CPU 适配。因而“原 gate + 原 core→联合臂”的约 1.585× graph 收益不能全算给 AMX redesign。共享 owned gate 后，诊断的 graph 从 80.71 到 74.25 ms，配对收益约 1.114×；其余 graph 时间仍主要在卷积、gate 准备与衔接。

## 可检验的硬件论证

1. 固定公平 CPU port：保留 FLA 的全局 Q/K、gate prefix、U/Z、Delta、状态 snapshot 及分开的 state/readout 阶段；使用 stock AMX/AVX-512、正确 BF16 边界、合理 CPU reduction、亲和性和参数调优。不要把基本移植错误当成贡献。
2. 把改动连到硬件成本：AMX BF16 右操作数布局及打包、FP32 recurrent state 在 SIMD 与 AMX 边界的转换、每核 2 MiB L2、64 核上 request/head owner 的任务数和不均衡。已有 C32 owner 的静态容量估计约 282.5 KiB，只能说明 L2 容量可行；不是命中率测量。
3. 单独消融每个真正的 redesign：局部 operand 生产/复用、状态与 readout 流水、chunk 大小、owner 调度。现有同 C64 和 C32 operator 证据支持 recurrence 改造，但不能用 operator 比值替代 layer/E2E 收益。
4. 四段 graph 的下一步候选是 conv/gate producer→owner 的局部交接。B4 完整 cohort 的 BF16 QKV 与 FP32 gate 各少一次全局写读，理论字节上界约 401.9 MiB；尚未实现或计时。B1 与 B4 的 1048-token 续写只有 32 个 owner，对 64 核直接融合可能损失生产阶段并行度。必须按实际 forward 与每核关键路径模型选择策略。
5. 若论文要使用“恢复到 GPU 耗时分布”，必须在同模型和边界上取得 GPU profile，并说明跨硬件的投影/MoE 相对性能。更稳妥的终点是证明公平 CPU port 的 KDA graph 开销为何偏高、哪些 AMX 专属设计把开销降下来，并诚实报告七指标及 Amdahl 上限。

## 原始证据

- 正式冻结分析：results/graph_joint_fair_v1/SUMMARY.md、analysis.json、status.json、manifest.json、plan.json。
- 同进程 graph 分项：results/M_B4_equal_v1/SUMMARY.md 与 analysis.json；B1 同理。
- CPU port 公平性与 GPU 源码映射：sources/GPU_PORT_BASELINE_CONTRACT.md、GPU_PORT_SOURCE_MAPPING.md、GPU_PORT_PORTABILITY_REPAIRS.md。
- 每核工作集与候选局部交接模型：SCOPE_COST_MODEL_20261128.md。
