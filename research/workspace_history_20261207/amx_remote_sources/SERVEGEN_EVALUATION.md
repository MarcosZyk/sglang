# ServeGen最小公平实验（2026-11-10）

本轮以当前模型层接收的token sequence几何为主轴，模态来源保留在sample provenance，不再作为独立性能分组。公开ServeGen提供生产派生的生成长度，而不是原始prompt/image；按source ID构造确定性代理文本，保留总输入token预算。完整模型使用Kimi-Linear-48B-A3B-Instruct；它是text模型。本文验证KDA及decoder的token-geometry效果，不把此replay表述为完整VLM视觉处理。

## 公平对照

两种实现均使用相同SGLang、完整checkpoint/BF16、AMX、64均衡物理核、scheduler、CM卷积、resident长norm、短norm原路径、进程/线程绑定及所有正确性和编排修复。旧未修复baseline退出当前比较。baseline A与B是同一实现的两次重复，用于测量同时期波动，不是两个baseline设计。唯一差异为kda_system C32/mode7与kda_optimality C32/mode7/tune7的KDA core operand production。

尚未集成的caller-owned输出、lean scratch、value-row切分和新调度候选不悄悄加入optimized。不将共享路径修复的端到端收益记为core优化。

## 六组最小workload

|检验变量|case|每请求输入tokens|B|总输入tokens|
|---|---|---|---:|---:|
|长度：短|S_B1|326|1|326|
|长度：中|M_B1|1286|1|1286|
|长度：尾部|L_B1|6843|1|6843|
|batch|M_B4_equal|1286×4|4|5144|
|batch|M_B8_equal|1286×8|8|10288|
|批内长度差异|M_B4_ragged|326/624/1286/2908|4|5144|

B1长度按全局p10/p50/p99选择；B4/B8从精确p50长度池中固定抽取不同sample。异长B4与等长B4固定相同聚合tokens，max/min=8.92。所有输出固定128tokens，以隔离输入几何，源输出预算另存。选样不读取历史speedup；失败重试保持相同IDs与输入token内容。

六组回答三项结构问题，而非遍历length×B的笛卡尔积。该最小集覆盖当前ServeGen分布中短、中和p99输入及4096-prefill分块，不能据此推导128K/256K serving或任意batch均受益。核数和算法参数的搜索空间已由独立kernel消融覆盖，不再为每个端到端case重新交叉所有核数。

## 测量与一致性

每个case依次运行baseline A、baseline B、optimized，顺序按case与rep轮转；共三次独立加载模型，6×3×3=54个主测量cohorts、171个请求。另有9个warmup和6个轻量geometry开关对照，均不计入主收益。

每cohort通过一次批量/generate提交嵌套input_ids及rid列表，使用SGLang现有BatchTokenizedGenerateReqInput原子派发。SSE index给出逐请求TTFT、完成时间及delivered-token TPOT，所有成员以同一HTTP提交时钟起算。4096-token prefill预算、max-running8、radix/overlap/mixed-chunk关闭，greedy且ignoreEOS。

轻量geometry记录实际每次forward的mode、tokens、B、seq_lens及prefix，不开启rusage/schedstat阶段profile。三种路径的实际执行计划必须完全相同，生成output IDs必须严格相同，prefill/decode总token数必须符合请求预算。仅总tokens相同不够；任何不同均拒绝该配对，不把HTTP到达导致的调度差异解释为core加速。

每独立进程的baseline耗时取A/B均值，再除以optimized；三进程取paired几何平均。E2E/TTFT/TPOT采用组内请求median，另保留最后请求完成的cohort makespan。完整18配对后才生成全矩阵GM。原始绝对毫秒、A/A差额、每轮比例和输出hash完整保留。低于1表示负面效果，不用旧baseline修复收益抵消。未完成结果不称为稳定收益或退化。

## 产物

当前执行目录：`reports/kda_system/servegen_minimal_v2_20261110/`。plan与payload在计时前冻结；REPORT.md、analysis.json、requests.csv、latency_contrasts.csv、batch_geometry.csv和AUDIT.json构成最终比较。入口`research/kda_system/run_servegen_minimal.sh`。

`reports/kda_system/servegen_minimal_20261110/`保留第一轮异长批提交不公平的失败，不进入当前结果。原315组及旧0.974795×统计属于历史；相关修复记录继续保存，但不增加当前比较路径。

程序、分析、编译均在Docker；统一清空LD_PRELOAD，验证64个worker均衡覆盖三个物理域；affinity不等于host isolation。计时持有共同.pipeline.lock，只暂停自有两项standby并在退出恢复原PID/cpuset/paused状态。
