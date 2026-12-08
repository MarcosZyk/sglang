# 固定64核的 decode layer 效果

同一批请求中，CPU-native FuseRow1相对GPU-design Base的完整KDA C++ kernel收益为1.155–1.568×，但该kernel只占代表性KDA decoder layer时间的2.26%–2.85%，实测整层收益仅1.002–1.012×。这支持“局部kernel优化的层级收益有限”的论文叙述；不能把代表层比例直接标成全model比例。

## 五个负载的主表

单位为μs。Layer时间排除完整显式缓存准备hook，保留正常投影、kernel/bridge、norm、MLP和派发。Base与Native共用固定P-worker AMX gate projection。

|B|Base layer|Native layer|Layer配对收益|Kernel配对收益|Base kernel占层比例|Amdahl预期层收益|
|--:|--:|--:|--:|--:|--:|--:|
|1|1110.08|1103.18|1.0070×|1.3916×|2.480%|1.0070×|
|2|1374.94|1365.24|1.0037×|1.5679×|2.388%|1.0087×|
|4|2149.03|2140.93|1.0035×|1.3146×|2.259%|1.0055×|
|8|2498.26|2473.46|1.0124×|1.2424×|2.557%|1.0050×|
|16|3755.06|3745.82|1.0021×|1.1545×|2.853%|1.0038×|

|B|Base kernel μs|Native kernel μs|完整KDA operator占Base layer|Layer A/A最大差异|
|--:|--:|--:|--:|--:|
|1|27.463|19.713|6.385%|0.650%|
|2|32.831|20.938|5.518%|1.364%|
|4|48.555|37.035|4.323%|1.597%|
|8|64.120|51.447|4.302%|0.807%|
|16|107.090|92.755|4.028%|0.236%|

“kernel占比”仅指优化的完整C++ short-conv/recurrence/norm计算体，不能指代整个attention模块。完整KDA operator还包括adapter、caller准备和torch.ops/C10 bridge，排除缓存准备后占4.03%–6.38%；前后线性投影等仍属于layer的其余工作。

Base/Native延迟分别是三组配对臂均值的中位数；收益为三组(A1+A2)/(2C)的中位数，组件比例也在各对内部计算后取中位数。因此主表两列延迟相除不必等于直接配对收益，各列中位数也不必来自同一对。数据全部保留，不跨旧kernel矩阵拼表。

可引用文件：[CSV](layer_batches.csv)、[逐对原值](layer_pairs.csv)、[JSON](layer_batches.json)、[LaTeX](layer_table.tex)、[PDF](decode_layer_scaling.pdf)、[SVG](decode_layer_scaling.svg)、[PNG](decode_layer_scaling.png)。图中误差条为三组配对比值的min–max，不是置信区间。

## 占比为何限制层收益

每对记录Base layer时间L、Base/Native kernel时间Kb/Kc。在“其余层内工作保持不变”的假设下，优化后的层时间为L−(Kb−Kc)，Amdahl层收益为L/[L−(Kb−Kc)]。它只使用本次同一组请求的时间，未套用历史kernel收益。

Kernel绝对节省中位数分别为7.75/11.89/11.65/12.51/14.34 μs，而完整layer为1.11–3.76 ms，所以直接收益预算约0.38%–0.87%。即使假设kernel耗时降为零、其余工作不变，五点的层收益上限也仅1.023–1.029×。这些是组件占比的Amdahl估计，不是硬件FLOPS/带宽latency bound。

实测layer提升约0.21%–1.24%，总体接近1×；多数点与A/A变化量同一尺度。不宣称每个微小正收益均有统计显著性，也不为制造显著性追加加载或删样本。不同B的层时间还包含投影、MLP等未优化工作，kernel收益峰值不应自动成为layer收益峰值。

实测层变化不全部等于kernel直接节省。B8的layer节省中位数30.61 μs，kernel直接节省12.51 μs，非kernel区域变化中位数18.36 μs；三对的非kernel变化均为正。它发生在完整layer其余区间，不是缓存hook的重复排除或C++时钟漏记，逐步时钟恒等式和调用数均已核验。本轮未把其余区间拆到具体算子，因此不将这18.36 μs归因于未测的缓存、频率或带宽，也不把整层1.0124×全部写成C++ kernel的独立贡献。其余B同样保存nonkernel_paired_saved_us和A/A记录；Amdahl预测的假设与实测层变化分开引用。

实验在全模型执行时把全部KDA层切换为Base或Native，测量layer_idx=1的完整KDA decoder layer；它不是只切换单层的反事实对照。上一层输出和运行环境的作用属于实际执行上下文。该代表层结果说明局部kernel改善被其余层工作稀释，不能直接得出全model精确占比或端到端加速。

可用于论文的表述：

> On 64 physical CPU cores, the CPU-native KDA decode kernel achieves 1.15–1.57× speedup across batch sizes 1–16. The optimized C++ kernel accounts for only 2.26–2.85% of the measured KDA decoder-layer latency, and the observed layer speedup remains near unity (1.002–1.012×). Layer timing excludes explicit cache-preparation work while preserving the cold-data protocol for every KDA call.

## 计时协议和正确性

沿用已推送kernel矩阵的P64设置：用户提供的物理组40–79和80–119各32核，worker编号交错，所有SMT兄弟预留；client/monitor/helper使用36–39的独立support核。iomp/hyper、HOT_TEAMS_MODE=1、THREAD_LIMIT=128，实际参与kernel的worker为64。固定形状公共AMX gate projection保持64→64，两种设计共用，不算Native独享收益。

每次KDA调用仍为cold_all。新增可选decode_layer_clock=true，对被测层的完整cache hook取wall time：slot读取、范围/参数构造、ctypes准备、CLFLUSHOPT/fence及元数据处理都在该排除区间。每层只排除一次hook，flush后不读取被清tensor数据、不prime team。新指标layer1_cache_excluded_ms等于完整layer wall time减完整hook区间；不能只减旧preparation_ns中的native flush时间。

投影、完整C++ kernel及真实fork/join、adapter/C10、归一化、输出投影、MLP等都计入layer。其他19个KDA调用同样保持cold_all；本轮没有提供包含人工flush的model时钟收益。新时钟保留正常benchmark计时记账开销，未宣称等于无instrumentation的serving端到端时间。

一次干净模型进程，五个B、每B三组A/C/A、每臂一次128-token输入/O64请求，首个EXTEND排除，63个实际DECODE步骤取均值。共65个记录请求含warmup、45个main请求、2835个main DECODE步骤、15组直接配对。没有三加载、多block、自动A/A重跑或额外核数扫描。

Docker功能检查[functional.json](functional.json)验证完整hook排除、返回值/原位修改/异常传递，以及真实B1的Base/Native输出和conv/recurrent state逐位一致、workspace增长为零。既有独立数学审计仍适用，native/decode.cpp及其.so没有改动。正式采样中同B的输出token IDs全一致，20个真实gate模块在每B main前均与原oneDNN逐位检查；所有main持久workspace/pool/packing/output-buffer增长为零。

[verification.json](verification.json)核验所有逐步时钟恒等式、cold_all范围及调用数、实际64个worker的单核affinity、源码/.so标识和完整恢复。恢复complete，无error/affinity mismatch，外部可运行userspace重叠为零。publication_accepted适用于记录协议下的代表层均值、组件比例和直接配对结果，不表示每个微小收益已显著，或完整model已测量。

## 保存与复现

源码支持先独立提交为dc4b0d1e65，结果保存在独立分支research/amx-kda-decode-layer-20261208；旧kernel主表和缓存标签不改。来源见[provenance.json](provenance.json)、[逐步分布](step_distribution.csv)及[原始归档清单](raw_manifest.json)。原始tar包含完整run/status/trace/isolation/restoration，留在AMX的research/kda_system/results/decode_layer64_20261208/raw_p64.tar.gz，清单记录大小及SHA；Git保留紧凑表格、图表、验证和配置。

在Docker中对已保存run执行summarize.py，再执行plot.py即可重建导出，不加载模型或重跑性能：
```sh
/opt/.venv/bin/python /workspace/research/kda_system/results/decode_layer64_20261208/summarize.py --run /workspace/research/kda_system/runs/decode_layer64_20261208/p64
PYTHONPATH=/workspace/research/kda_system/build/plot_deps /opt/.venv/bin/python /workspace/research/kda_system/results/decode_layer64_20261208/plot.py
```
