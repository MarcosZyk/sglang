# 保留结果及使用范围

新增 [Section3 AMX CPU inversion 实测证据](section3_inversion_20261224/REPORT_CN.md)：P64/B1/H32/D128，同输入回放，零模型加载，不重复Section5。8K原G=22.431 ms，插桩偏差+0.24%；inverse+U/Z归因为2.834 ms（12.60%），Stage1时间倍率1.303×，Scan+Out=10.171 ms（45.24%）。五长度所有插桩中位数偏差<3%，输出/state逐位一致，计时零增长、实际64-worker FTZ/DAZ/RNE与隔离恢复通过。Work六长度74–2368 MiB与initialized_bytes精确核对，外部prefix另列；当前N/A/V scratch为569.5/392/344 KiB/active worker，A/V旧需求数字应修订。PMU在实验容器EPERM，未测DDR5流量，保留G/N降级曲线；没有明显缓存阈值跳变。STREAM-style逻辑带宽590.88 GB/s；config驱动8K矩阵/求解FLOPs占比2.4994%，可四舍五入2.5%。1K G一次尖峰A/A75.89%全量保留，辅助观察不作精确结论。阶段时延不冒称纯memory tax或理论FLOPs倍率，原生产.so未覆盖，图表、全部样本与来源/恢复回执已归档。

最新 [统一FTZ/DAZ后的固定64核 L/G/V 三层 prefill 六长度主表](prefill_llama_uniform_20261223/REPORT_CN.md)：P64/B1、1K–32K，一次模型加载，108个正式请求与36个必要预热全部保留。G/V kernel/layer/model直接收益范围为2.422–2.800/1.120–1.246/1.102–1.121×，L/V为7.567–10.667/1.665–2.343/1.488–1.763×。全部实际64-worker FTZ/DAZ/RNE、数值/原移植一致性、零主计时扩容、实际绑核与清理恢复通过。原/移植配对性能差最大4.52%；L各长度20层最慢/最快的中位时延比仅1.064–1.100，旧少数层慢路径消失。同一实测pair的KDA节省解释L/V model节省的92.22–99.95%，组件可相加核对；新旧G/V model绝对时延最大变化0.70%/0.57%。L kernel/layer最大A/A为17.51%/11.18%，如实保留，不自动扩测。三层曲线、20层分布、原始样本及所有SHA/恢复记录均已保存；比较为同一SGLang模型栈内替换KDA，不是整个llama.cpp引擎比较。此前未统一环境的六长度L表只作历史记录，以本组替代论文主对照。

前置 [llama.cpp FTZ/DAZ 不一致诊断与公共修复](prefill_float_env_20261223/REPORT_CN.md)：仅 P64/B1/4K，一次模型加载及两层同输入回放。G/V 已有 worker 内 FTZ/DAZ，旧 L 没有；少数模型层的临时 state 次正规值造成额外开销，20 次 KDA 解释 515.58 ms 模型节省中的 508.18 ms，三层占 KDA 节省 90.89%。原 kernel 首层开关为 382.86→50.01 ms（7.66×），代表层仅 1.02×；最终输出/state逐元素相等。统一实际计算 worker 后，4K L/V kernel/layer/model 为约 10.23/2.06/1.78×，旧 model 的 2.23× 被放大。全部采样、构建和分析在 Docker，零主计时扩容、实际 MXCSR/绑核与清理恢复通过；kernel/layer 最大 A/A 15.55%/10.33% 如实保留。六长度旧 L 表不作为最终架构归因证据，未自动重跑或外推另外五点。

历史 [固定64物理核 L/G/V 的 kernel、layer、model prefill 三层比较](prefill_llama_three_level_20261223/REPORT_CN.md)：P64/B1六长度，一次模型加载，G/V与L/V各3组直接A/C/A，108个正式请求全部保存。旧环境下V相对原llama.cpp KDA的kernel/layer/model收益范围8.36–11.93/1.77–2.43/1.83–2.23×，其中L model收益受到上述FTZ/DAZ遗漏污染，待同策略重测；G/V三层时延与上轮同setting最大差5.02%。未修改的b13598 GGML源码和许可证已纳入test stack，原/移植六长度输出state逐位一致、配对latency差最大3.47%，跨storage/slot/续算与完整operator验收通过，主采样零增长、实际绑核与清理恢复通过。三层是公共SGLang模型栈内KDA替换，包含公共BF16接口适配，不是完整llama.cpp引擎对比。32K V kernel范围31.13–36.61 ms及全部A/A如实保留；图中标出六次实际请求的min/max，无自动扩测。原因总结见[LLAMA_KDA_DESIGN_CN.md](../LLAMA_KDA_DESIGN_CN.md)。

新增 [llama.cpp 外部 CPU KDA prefill baseline](prefill_llama_cpp_20261222/REPORT_CN.md)：P64/B1/H32/D128、六长度的同输入 kernel 回放，V/L 直接收益为8.593/9.159/9.934/10.999/11.126/10.356倍，G/V也在本组重采。上游 b13598 的 KDA 算法未修改，GGML_OPENMP共用iomp，数值/state、实际绑定、零计时扩容与恢复通过，90个时钟全部保留。1K的G有71.33%最大A/A尖峰，该G点仅作探索记录；L最大A/A为5.32%。这是冻结输入回放，不能与真实serving主表的V绝对延迟混拼；本组仅为kernel回放，后续三层比较见上面的20261223结果。

最新Prefill六长度主消融见[完整G→N→A→V](prefill_full_ablation_20261222/REPORT_CN.md)：P64/B1/H32/D128、L=1k/2k/4k/8k/16k/32k，G→V直接收益3.075/2.743/2.845/2.799/2.772/2.692×。G→N、N→A、A→V范围1.289–1.556/1.528–1.747/1.204–1.298×；72pair全部为正。N的incoming合并已是公共底座，V在同一executor上做private pv2，N/A实际32owner、V64value worker。一次真实捕获模型加载，一个回放进程，216主样本全量保存；输出/state、零增长、实际绑定和恢复通过，已有.so未覆盖。1k最大A/A为12.45%、32k V有波动，保留实际范围，没有自动扩测。此为kernel长度消融，不更新旧内部模块百分比，不替代layer/model收益。

当前Prefill单负载主对照见[共同BRGEMM合并后的G→N→A](prefill_common_merge_20261221/REPORT_CN.md)：P64/B1/L4096，N=C64/W1/flags4、A=C32/W8/flags3，合并作为公共底座。G→N **1.317×**、N→A **1.725×**、直接G→A **2.183×**；新旧N输出/state逐位一致。复用已验证native.so，零模型加载，27主样本全部保存，数值/零增长/实际flags与绑核/恢复通过。旧边界保持原值，不将跨轮微小变化归因合并，不拼接局部比值。本轮未重跑内部消融或论文多长度矩阵。

新增 [Prefill operand / BRGEMM 拆分收益](prefill_pack_gemm_split_20261221/REPORT_CN.md)：P64/B1/L4096、寄存器保持开启，C64/W1与C32/W8下仅operand优化为 **1.265×/1.357×**，仅合并incoming BRGEMM为 **1.005×/0.974×**，没有稳定正收益。先合并后再加入operand仍获 **1.258×/1.341×**，支持第二模块主要来自vector→AMX生成/转换/布局处理。单进程零模型加载、8边72主样本全量保存，功能/零增长/绑定/恢复通过，原canonical.so哈希不变；不与旧局部数据拼接总收益，不宣称其它shape上矩阵合并无收益。

旧边界 [Prefill G→N、N→A 直接收益](prefill_flow_ablation_20261221/REPORT_CN.md)：P64/B1/L4096 的同一真实层输入，G→N **1.314×**、N→A **1.706×**、直接G→A **2.187×**。G为CPU/AMX上的canonical GPU flow；N/A保持每head单worker，第二步为寄存器、operand/GEMM、C/W优化包。固定输入buffer逐次覆盖，最终27个C++主样本全量保留，数值/零增长/绑定/恢复通过；前两轮入口诊断单独标记。该单点支持G→N有效，不替代多长度论文矩阵或layer/model实验，也不把局部比值相乘。

新增 [Prefill N→A 三模块内部消融](prefill_module_ablation_20261221/REPORT_CN.md)：P64/B1/L4096 的真实首层输入，完整 C++ recurrence 直接收益1.752×；寄存器、operand/GEMM、C/W逐步增量降延迟20.73%/19.51%/11.93%。完整 A 上前两模块净作用为10.95%/27.74%，反映 C 改变后的交互。一次 warm-only 模型捕获、一个回放进程、六条边各3 A/C/A，54个主样本全部保留；同C逐位、跨C数值、零增长、64-worker/32-owner均衡绑定和隔离恢复通过。此为单负载内部设计分析，未替代正式 G→N→A→V 或 layer/model 论文主表。

新增[固定64核decode layer五batch结果](decode_layer64_20261208/REPORT_CN.md)：沿用公共固定team与逐调用cold_all，完整layer时钟排除完整显式缓存准备hook。B1/2/4/8/16的kernel收益1.392/1.568/1.315/1.242/1.155×，实测layer收益1.0070/1.0037/1.0035/1.0124/1.0021×；优化的C++ kernel仅占代表KDA decoder layer的2.26%–2.85%。同一模型进程、15组直接配对，数值/token/workspace/实际绑定/恢复验收通过，全部样本保留。多数层微小收益接近A/A波动；Amdahl估计与非kernel区间变化分别报告，不宣称全model精确占比或微小收益均显著。旧含flush的layer/model时钟不能重标为此新口径。

当前decode论文主表为[逐调用冷缓存、修复派发后的完整C++ kernel](decode_cold_topology_20261208/REPORT_CN.md)：固定P64扫B1/2/4/8/16收益1.363/1.589/1.316/1.242/1.166×；固定B8的P32/48/64/80 Native为85.021/66.903/51.849/52.996 μs。实际P-worker、SMT预留、所有main持久增长为零、20个真实gate模块逐位核验和环境恢复通过，八点均值与直接收益已标publication_accepted。48核旧异常消除，80核平台与关键4-head粒度相容。4个孤立尾部尖峰全部保留，未定位其具体机制，对收益的敏感性最大0.094%；不宣称尾延迟已解决。

公共派发修复证据见[固定P-worker AMX投影与物理拓扑](dispatch_topology_20261208/REPAIR_NOTES_CN.md)：oneDNN实际44→KDA48的team切换，修复为P→P；P48 BMM后空region中位数28.678→6.458 μs，完整projection+CPP也下降。Base/Native共用修复，不能算成Native独享收益。全部18次诊断及失败/排除记录已归档。

以下decode旧扫描和分项诊断保留历史数值与原缓存口径；它们不是当前cold_all+fixed-team主表，不与新八点混拼。

新增[decode 冷缓存协议与 baseline 审计](decode_cold_audit_20261208/REPORT_CN.md)：原 Triton decode 的 BV32/四个 value tile、数学流程和 BF16 边界与 Base 对应；独立参考20项检查通过，Base/Native及冷缓存前后均逐位一致。每次调用的 cold_all 已在 service/kernel 导出及唯一微 runner 中强制，生产 native/.so不变。此次零模型、零性能样本。此前所有 decode 表使用自然 serving 或热/仅冷 state 的诊断条件，保留原值；它们没有逐调用 cold_all 保证，待同协议重测前不作为冷缓存论文结果。实际 BF16 BMM走oneDNN AMX，简单关闭MKL dynamic或重跑不能据此消除已有team派发。

新增负载差异诊断：[B2/P64、B8/P48、B16/P64 的定量核实](decode_workload_diagnosis_20261208/REPORT_CN.md)。B2 是整 head 任务数达到全部 worker 的拐点；P48 的 BMM 后关键入口多约25.9 μs、工作少约9.5 μs，空 region 支持已有 team 派发成本，未新建 worker；B16 的真实 Native 工作占比约93%，固定融合节省被稀释，冷 state 对照支持缓存驻留影响。四个短微进程加一次 P64 模型加载，数值/绑定/workspace/恢复通过，生产代码及论文主表不变；诊断探针和热回放不替换主表。

新增完整C++扫描：[固定64核五batch与固定B8四核数](decode_cpp_sweeps_20261208/REPORT_CN.md)。B1/2/4/8/16收益1.398/1.639/1.367/1.363/1.184×；B8下P32/48/64/80的Native为81.843/85.507/51.150/97.447 μs，64核最优、扩展非单调。四档各一次加载，生产源码/.so与C++主时钟验证一致，数值引用/实际负载/workspace/绑定/来源/恢复通过，原始记录、CSV和论文图表已保存。本轮未追加机制诊断。

新增C++主时钟验证：[B8/P64完整decode kernel](decode_cpp_clock_20261208/REPORT_CN.md)。同一批请求的C++ Base/Fuse为70.272/51.385 μs、配对收益1.368×，外层operator为114.230/96.369 μs、1.185×；共同边界外成本约44–45 μs。仅改变计时口径，生产计算不变；Docker内一次加载、数值/workspace/绑定/恢复检查通过，保留全部原始记录。此前矩阵保持原外层标签。

新增机制诊断：[当前 decode 设计的收益与成本](decode_design_cost_20261208/REPORT_CN.md)。仅 B8/P64 一次加载；preparation 去重配对省3.559 μs，阶段融合省15.128 μs，寄存器消费无净收益（−1.026 μs）。另记录约53 μs的Python/torch.ops/C10公共成本及生产q常量spill指令；诊断数据不替换论文主表，生产native源码/.so未改。

新增负载扫描：[固定 64 核的 B1/2/4/8/16 decode kernel 结果](decode_batch64_iomp_20261208/REPORT_CN.md)。一次模型加载、相同生产实现和 iomp 常驻 worker 配置；CPU-native FuseRow1 相对 GPU-design CPU Base 收益为 1.108/1.203/1.173/1.215/1.141×。五档数值、workspace、绑定与恢复检查通过，保留全部原始样本，未追加原因诊断。

新增完整扫描：[最新 iomp B8 decode 的 32/48/64/80 核结果](decode_core_scaling_iomp_20261208/REPORT_CN.md)。使用相同生产 native、常驻 worker 配置、关闭 cost/task 插桩；四档各一次加载并全部通过验收。FuseRow1 为 129.350/132.971/97.177/142.012 μs，64 核最优；保留全部原始样本，不宣称单调扩展。

新增修复验证：[预创建并固定 OpenMP worker](persistent_workers_20261208/REPORT_CN.md)。通过共享 Intel runtime 保留并逐核绑定 worker，BMM 继续正常并行；记录剩余 team 调度成本。Base/FuseRow1 共享工程修复，数据用于运行时验证，未覆盖论文主表。

新增定量诊断：[P48/P80 decode 的线程组启动开销](decode_overhead_20261208/REPORT_CN.md)。真实服务反事实把P48/P80的入口增量量到155/1373 μs，解释97.3%/99.5%的operator差值；计算工作时间基本不变。固定team的诊断对照在P48使BMM+KDA更慢，在P80更快，未作为生产优化或新论文主表。

新增诊断：[B8 decode scaling 的线程组重建问题](decode_scaling_diagnosis_20261208/REPORT_CN.md)。已确认前置 BMM 改变 OpenMP 线程组，真实 P80 KDA 调用新建 16 个 worker；任务覆盖与绑核正确，等待策略对照不足以单独解决问题。

[B8 decode 的 32/48/64/80 物理核原扫描](decode_core_scaling_b8_20261208/REPORT_CN.md)保留全部数值和原始证据。论文定稿待线程组复用修复后裁决，暂不以该曲线解释 kernel 计算扩展性。诊断插桩数据不替换主表。

以下是整理前保留的记录，清理时未新增性能采样。旧文件的原始内容与哈希保留；其中旧三加载/门禁措辞只描述当时协议，不约束未来实验。原路径可按 evidence_manifest.json 和 Git 历史定位。源码快照/旧 runner 在历史提交中恢复，当前结果目录不含旧可执行实验脚本。

- private_shared：已完成的六长度 S3→Shared 直接配对裁决，含原始样本、数值验证和恢复记录。它只支持 private/shared 对照，不能替代 G→S3 主实验。
- functional：保留已完成的数值、workspace、协议修复记录；旧的阶段性报告、失败运行和 publication_check 已移入 Git 历史。功能通过不表示全套论文性能结果完成。
- stopped_prefill：用户停止的长输入探索。只有 raw/completed_loads_summary.csv 是两个完整加载的汇总；其余旧 summary.csv/paired.json 含第三加载的部分数据，不能引用为完整矩阵结果。停止详情见 STOPPED_PROGRESS_CN.md。
旧 prefill/decode/core-scaling 主表已被 review 指出环境、负载或执行口径问题，因此从当前目录移除，仅在清理前的 Git 历史中保留。当前干净结果不足的部分保持待办，不通过改标签补齐。

当前已验证的实现和历史性能结论分开。没有将全部旧数据改标为 publication_accepted；未完成、被否定或仅诊断的数据均按上述范围使用。
