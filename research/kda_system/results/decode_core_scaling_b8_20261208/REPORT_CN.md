# B8 decode kernel 核数扩展结果

2026-12-08 诊断补充：已确认前置 BMM 改变 OpenMP 线程组、KDA 重建 worker 的运行时问题；真实 P80 调用任务覆盖和绑定正确，但新建了 16 个 worker。本组原始数值及 SHA 保留，论文定稿状态待修复后的裁决，暂不用于解释 kernel 计算扩展性。详见 [异常诊断](../decode_scaling_diagnosis_20261208/REPORT_CN.md)。后续[定量诊断](../decode_overhead_20261208/REPORT_CN.md)已把P48/P80的主要异常定位到parallel入口阶段，并以真实服务对照核实。以下是当时扫描的原始报告。

当前 FuseRow1 在 32→64 物理核下获得 1.227× 的绝对时延扩展收益（降低 18.5%），但 48 和 80 核明显退化。B8 的 256 个 whole-head 任务足以让 32/48/64/80 档的所有 worker 分到任务，这仍不足以保证单调扩展。本组不能支撑“增加核数必然更快”的论文叙述。

代码基线为 1b490de0ee9547274c160a99165c626b50bcd1ca，实验分支 research/amx-kda-decode-scaling-20261208。native 与 runtime 均未修改；修复的实验入口/清理/计时范围检查不计入设计收益。Base 和 FuseRow1 均运行在同一台 AMX CPU 上，Base 不是 GPU 硬件计时。

固定 Kimi-Linear-48B-A3B-Instruct、BF16、TP1、H32/D128、FP32 recurrent/conv state；B8，各 128 输入 tokens、64 输出 tokens、greedy 且忽略 EOS。输入是 inputs/prompts_b16.json 前八条不同 prompt，无 cache，prefill 固定 S3。使用真实服务请求上下文，主表仅报告选定 KDA 层的完整 decode 算子及 dispatch：conv/SiLU、gate/beta/QK norm、recurrence、gated norm；排除投影、Layer/MoE 和完整 model 时间。每次 B8 batch step 的时延不再除以 8。

硬件为 Intel Xeon 6982P-C，1 socket、120 物理核、每核 2 个 SMT 逻辑核、OS 单 NUMA 节点。每档 compute worker 每物理核只绑一个逻辑 CPU，容器同时预留其全部 SMT 兄弟及服务核。沿用当前均衡 worker 顺序和显式 OMP_PLACES；OMP_NUM_THREADS=OMP_THREAD_LIMIT=P、OMP_PROC_BIND=true、OMP_WAIT_POLICY=ACTIVE，MKL=P、OpenBLAS/NumExpr=1。容器 CpuQuota=0（未设置），宿主根及 amxexperiment.slice 的 cpu.cfs_quota_us=-1；这些是配置核查，不是 PMU 或利用率测量。旧未隔离、排序绑核、unset wait policy 的结果不混入本表。

各档主数据来自一个独立模型进程，Base/FuseRow1 各两次预热，再测三组 A/C/A，每臂一次请求；每臂取 63 次实际 DECODE 步的均值，首步 EXTEND 排除。绝对 Base 时间为三组 (A1+A2)/2 的中位数，FuseRow1 为三个 C 的中位数；同核数设计收益为三个 (A1+A2)/(2*C) 的中位数。跨核数扩展是独立加载之间的绝对时延比较。没有第二轮核数扫描、三个 block、A/A 门禁重测或额外层/模型实验。

|物理核数|Base μs / B8 step|FuseRow1 μs / B8 step|同核数配对收益|FuseRow1 相对 32 核扩展|A/A median / max|
|---:|---:|---:|---:|---:|---:|
|32|156.081|128.807|1.212×|1.000×|0.275% / 0.941%|
|48|329.051|275.736|1.203×|0.467×|1.221% / 2.388%|
|64|145.130|104.971|1.383×|1.227×|0.917% / 1.776%|
|80|1606.607|1479.925|1.111×|0.087×|1.680% / 10.850%|

总计 12 组直接配对、36 个主请求、2268 次有效 DECODE batch forward。输入 SHA 和输出 token IDs SHA 在全部核数和 arm 间一致；主 DECODE 的持久 workspace 增长、decode packs/workspace allocations、activation pool misses、MoE reserve 均为零。实际 batch、63 个 DECODE 步、无 cached tokens、worker 绑定以及原始时钟重算均通过核验。前后隔离恢复记录完整；最终仅剩容器 init/sleep，其他容器恢复原状态。

离线功能核验没有加载模型或计性能样本：同一捕获的真实 B8 DECODE 输入，在 32/48/64/80 OpenMP 线程和 Base/FuseRow1 下，输出、八个活跃 slot 的 conv state、recurrent state 均与 Base/32 逐位一致且有限，稳态 decode workspace 增长为零。这是任务划分的功能核验，不是额外物理核性能实验。

为判断 80 核均值是否仅受少数尖峰影响，分析已有主样本的逐步 kernel 时钟，没有新增采样。FuseRow1/80 的 189 个主 DECODE 步中，188 个超过 1 ms，逐步中位数为 1.270 ms、最大值 26.345 ms，3 个超过 10 ms。尖峰抬高均值，但典型步骤本身也明显变慢。32/48/64 核的逐步中位数分别为 127.591/271.142/103.787 μs，均没有超过 1 ms 的主步骤。逐步分布只用于诊断，不替代主表的每请求有效步均值。

静态任务几何：FuseRow1 的 256 个任务在 32/48/64/80 核时，每 worker 分别处理 8、5–6、4、3–4 个 head；80 核最忙 worker 仍处理 4 个 head。Base recurrence 为 1024 个 V32 任务。没有测量阶段同步、线程重建、频率或带宽，不能将非单调变化定量归因于其中任一项。48/80 退化说明先前 B1 的任务数不足不能单独解释当前全部现象。

执行中修复了三处实验代码问题，完整记录不删：启动探测 DECODE 的初始标签从不支持的 G 修正为 Base，并显式指定启动 prefill 路径；服务退出时 /proc 短暂不可读的 IPC 检查增加最多 15 秒的收尾等待；decode workspace 检查范围对齐 63 个 DECODE 步，EXTEND 的增长保留但不计入 decode 稳态检查。

P32 的失败启动和 P48 被错误 workspace 范围检查中止的运行分别封存在 raw/failed_startup_p32.tar.gz、raw/failed_scope_p48.tar.gz，均不进入主表。P32 主采样完整，只因退出竞态在初始 status 中暂未通过 IPC 清理；确认原 PID 已退出、清理无引用缓冲并核验隔离恢复后，以 cleanup_reconciled.json 接纳，保留原 status 及 SHA，未重采样。P48 在修正范围后重新完成同进程配对，其 DECODE 路径未改。A/A 只作描述，没有根据 5%/10% 删样本或复跑。

[kernel CSV](kernel_scaling.csv)、[直接配对](kernel_pairs.csv)、[LaTeX 表](kernel_table.tex)、[数值核验](numerical_validation.json)、[源码/二进制和环境](provenance.json)、[逐步分布](kernel_step_distribution.json)、[完整原始记录索引](raw_manifest.json)。原始 tensor capture 留 AMX 服务器，路径、字节数和 SHA 见 manifest。主表是一次核数扫描的观察，不给跨加载置信区间；小幅差异与 80 核的 A/A 波动需按此范围解读。
