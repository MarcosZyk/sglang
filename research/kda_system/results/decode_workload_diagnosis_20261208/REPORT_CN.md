# Decode 三个负载现象的定量核实

三个现象均有代码结构和实测证据，未发现任务漏并行、错误 batch、当前 worker 重建或临时 workspace 扩容。B2/P64 是任务粒度的拐点，B16/P64 是工作段增长稀释固定节省；B8/P48 有可复现的 BMM 后 team 派发损失。“测量可信”不表示 P48 的运行效率已经理想。

本报告是诊断，保持[论文完整 C++ 主表](../decode_cpp_sweeps_20261208/REPORT_CN.md)和生产实现不变。主表来自提交 ebf062785e。这里的 Base 是 GPU-design 的 CPU 移植三阶段，Native 是 CPU-native FuseRow1，不是 GPU 硬件时延。P 表示分配的物理核/计算 worker 数，包含执行主线程；B 表示实际 DECODE batch。固定 H32/D128、L128/O64、TP1、BF16 输入/FP32 recurrent state、iomp ACTIVE，与主表一致。

## 1. 为什么 B2/P64 的收益最高

主表完整 C++ 时延及直接配对收益：

|P64 的 B|Base μs|Native μs|配对收益|
|---:|---:|---:|---:|
|1|25.292|18.093|1.398×|
|2|31.732|19.362|1.639×|
|4|49.614|36.407|1.367×|
|8|69.191|51.150|1.363×|
|16|115.237|97.330|1.184×|

绝对时延和收益按主表原有口径分别汇总，收益不是强制用表中两个绝对数相除。B2 的三个直接配对收益为 1.653/1.609/1.639×；它高于相邻负载不是单个异常样本造成的。

[native/decode.cpp](../../native/decode.cpp) 的 Native 只有一个 `schedule(static)` region，每个 request/head 是一个任务。Base 有 conv、preparation+recurrence、norm 三个 region；recurrence 每 head 分成四个 value32 任务，每个任务重新生成 operands。

|B|Native 总任务|P64 中做 head 工作的 worker 上限|每个活跃 worker 的 Native head 数|Base recurrence 每 worker 的 tile 数|
|---:|---:|---:|---:|---:|
|1|32|32|1|2|
|2|64|64|1|4|
|4|128|64|2|8|
|8|256|64|4|16|
|16|512|64|8|32|

B1→B2 时 Native 从半数 worker 有 head 任务变为全部有任务，关键 worker 仍只处理一个 head，时延仅增长约 7%；Base recurrence 每 worker 的 tile 数翻倍，完整时延增长约 25%。因此 B2 刚好取得完整 head 并行度，又保留较高的固定开销节省占比。B4 起 Native 也要让每 worker 串行处理多个 head；减少两个 region 和重复 preparation 的优势继续存在，但相对收益被更多工作稀释。这是当前任务粒度下合理的负载拐点，不代表已经测得全部执行单元饱和。

## 2. 为什么 B8/P48 没有比 P32 快

主表 Native 为 P32 81.843 μs、P48 85.507 μs。理论工作量方面，256 个 head 在 P32 为每 worker 8 个，在 P48 为每 worker 5–6 个，确有减小关键路径的余地。

短回放沿用真实 B8 capture 的 BMM shape/stride、同一个已编译生产 kernel、相同 fixture 和逐 worker 绑定；分别记录 steady 与真实 shape 的 BMM 前置条件。[micro_summary.csv](micro_summary.csv) 中 BMM 后 Native 探针的关键路径如下，单位 μs：

|核数|关键 worker 的工作跨度|关键 worker 入口延迟|最后工作完成至 return|C++ 内 region 之外|完整 C++|
|---:|---:|---:|---:|---:|---:|
|32|40.656|2.922|1.684|1.303|46.565|
|48|31.167|28.845|1.470|1.450|62.931|

P48 的工作跨度减少 9.489 μs，但关键 worker 入口增加 25.923 μs，最终完整 C++ 多 16.367 μs。工作确实分散到了更多核，收益被进入工作段前的成本抵消。这里选择最后完成工作的 worker，再把其入口、工作跨度和收尾相加；没有把最晚入场时间与所有 worker 的工作求和，也没有把整个入口跨度解释为所有核都在串行等待。

空 region 不做 KDA 数学计算或 state I/O，给出独立对照：

|P48 Native 条件|steady μs|前置 BMM 后 μs|增量 μs|
|---|---:|---:|---:|
|空 parallel region|5.871|34.205|28.335|
|无逐 worker 探针的生产 C++|33.306|61.697|28.391|

两个增量几乎相同。P32 的空 region 仍约 6–7 μs，没有同等增长。P32/P48 无逐 worker 探针的 BMM 后生产时延分别为 44.593/61.697 μs，也保留该趋势。

因此可以把损失定位到 BMM→KDA 的已有 worker team 恢复/派发路径，包括参与 team 的选择、派发和到场同步；不能称为新的线程申请或 malloc。BMM 前后新增 worker 为 0，workspace 增长为 0。配置从始至终是 OMP_NUM_THREADS=OMP_THREAD_LIMIT=MKL_NUM_THREADS=P，未写死 64 核，也没有测量 BMM 内部实际 team size。

此前[常驻 worker 的真实服务记录](../persistent_workers_20261208/REPORT_CN.md)在 P48 量到约 25.739 μs 的 parallel 入口且新 worker 为 0，支持当前约 26–28 μs 的诊断量级。旧记录采用最晚入场端点，本次采用关键 worker 入场端点，二者不能当成完全相同指标。无需再加载 P48 模型重复证明这条已观察到的机制。

这些短回放的 state 更热，不能把 16.367 μs 直接等同于论文服务 P48−P32 的 3.665 μs；两者工作段的缓存状态不同。证据足以解释“加核后计算更快，但整体没有改善”的机制，没有完成主表跨进程差值的逐 μs 分摊。P48 数据有依据，运行时派发成本仍是可优化的问题。

## 3. 为什么 B16/P64 的收益降至 1.184×

主表中 B8→B16，Native 时延从 51.150 增至 97.330 μs；直接配对节省却只从 18.403 变为 17.907 μs。相同量级的绝对节省作用在约两倍的时延上，收益自然从 1.363× 降到 1.184×。

一次真实模型加载对 B2/B8/B16 记录了相同完整 C++ 时钟及 region/worker 边界。Native 的关键路径均值如下：

|B|关键 worker 工作 μs|入口+收尾 μs|C++ 内其他 μs|完整 C++ μs|工作占比|
|---:|---:|---:|---:|---:|---:|
|2|16.169|4.013|2.232|22.414|72%|
|8|47.992|4.208|2.385|54.586|88%|
|16|92.242|3.965|2.564|98.771|93%|

B16 增长主要在 worker 工作段，入口和收尾仍约 4 μs，没有随 batch 翻倍。Base 三个 region 的入口+收尾合计为 B2 12.743、B8 14.021、B16 12.968 μs，比 Native 多约 9–10 μs，基本固定。融合因此更擅长减少小负载中占比高的固定成本，不能保证 batch 翻倍时绝对节省也翻倍。完整分段见 [service_partitions.csv](service_partitions.csv) 和 [service_stages.csv](service_stages.csv)。

数据消费的缓存状态也会改变两种设计的相对优势。为避免把热回放当成真实模型，另做仅清 recurrent state 的受控对照：前置 BMM 后用 CLFLUSHOPT+SFENCE 在计时区间外清该 state，所有数值和生产计算保持不变。

|P64 的 B|热 state、前置 BMM：Base/Native μs|冷 state、前置 BMM：Base/Native μs|
|---:|---:|---:|
|2|30.396 / 17.913|48.912 / 31.932|
|8|48.558 / 26.732|102.277 / 76.125|
|16|83.740 / 44.892|173.890 / 136.418|

B16 的生产 C++ 比值由热回放约 1.865× 降至冷 state 约 1.275×，空 region 仍约 7 μs，增长落在工作段。这个对照支持 state 消费/缓存驻留能削弱相对优势，不能证明主表 1.184× 的每一 μs 都来自缓存，更不能将完全冷 state 视作真实服务的精确模拟。

机器为 Xeon 6982P-C，单 NUMA domain，L1D 48 KiB、每核 L2 2 MiB、共享 L3 约 504 MiB。20 个 active KDA 层的 FP32 state 在 B8/B16 约为 320/640 MiB，B16 超过 L3 是容量线索；模型其他访存也会置换 state。此次没有测 cache miss、TLB 或频率，不将它们作精确归因。三个 CPU 编号区间只是绑核顺序，不是三个 NUMA 节点。

两种实现都对每个 state 元素读一次、写一次。Base 的 tile32 中间多遍读写发生在固定 16 KiB 栈 scratch，不是反复把整个 state 从 DRAM 读写。生产 worker scratch 固定在栈上，输出/中间 workspace 由 caller 复用，未观察到重复扩容。

## 测量范围、正确性和保存

主表保持 1.639/1.363/1.184×。本次真实服务带诊断探针的 B2/B8/B16 为 1.685/1.404/1.262×，见 [service_pairs.csv](service_pairs.csv)；探针对 Base 三个 region 与 Native 一个 region 的影响不同，所以不以这些收益覆盖或重标主表。微回放各条件是 24 个固定样本的均值；真实服务分段是主 DECODE 步的均值，Base 两臂 126 步、Native 一臂 63 步。它们都用于机制分析，不混入论文主表的三组配对中位数。

共四个短微诊断进程、零模型加载，另一次真实模型加载。微诊断总计 1872 条记录（含生产、probe、empty），16 项 output/conv state/recurrent state 与生产逐位一致；真实模型共 12 个预热、9 个主请求、567 个主 DECODE batch 步。每点固定预热，单轮记录，没有三加载、repeat block 或自动重跑。任务覆盖、实际 batch、单 CPU worker 绑定、worker 身份和 workspace 检查通过。

全部构建、运行、功能检查、采样和统计在 Docker 中完成。每次预留所用物理核的全部 SMT 兄弟，每 worker 只绑一条逻辑核，服务辅助核独立；外部 userspace overlap 最大值为 0，各次隔离恢复通过。最后 lock 和 30000 端口已释放。生产源码及二进制 SHA 与主表一致：

```text
native/decode.cpp  2d31376553591f80f3ca5d226401bbfa13ae4ac73d04e11a7d59cc8143143c8e
production .so    d233b341504687fc2a4d89a96e41994d91c634bff6aa6199abbd2833569aedc7
```

[paper_reference.json](paper_reference.json) 保存原主表引用；[各微条件汇总](micro_summary.csv)及各 *_provenance.json 保存配置、样本数、编译来源和正确性；[service_provenance.json](service_provenance.json) 保存真实服务输入输出及生产标识。[raw_manifest.json](raw_manifest.json) 索引全部原始记录、逐步时钟、tokens、日志、配置和隔离恢复归档，SHA 已复核；[final_sanity.json](final_sanity.json) 保存最终状态。

三个真实 decode capture 保留在 AMX 的 ignored runs 中，路径/大小/SHA 见 [capture_manifest.json](capture_manifest.json)，不重复打入 Git 结果归档；未使用的 prefill capture 已删除。归档中的 service_p64/load0/layer_trace.jsonl 可按 main/DECODE/variant 筛选，用 cost_cpp_us 和 cost_report 的 region 入口、worker 入口/完成、region 返回重新计算上述分段。每 region 选择最后完成的 worker；多 region 则分别分解后求和，不相加各 worker 的并行工作。

代码和结果隔离在 research/amx-kda-decode-workload-diagnosis-20261208 分支，代码提交 ae8496f4af/bba1d621ff/a59ea4c712。只保留 bench/diagnose_decode_workload.py 的正式 runner、现有独立诊断库和完整结果，不保留重复临时 CSV 目录及一次性汇总脚本。本次问题已经回答，不继续扩测。
