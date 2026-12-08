# 当前 decode 设计：收益来源与成本

当前收益主要来自三个阶段合并成一次 whole-head 调用。Preparation 去重有小幅净收益；逐行寄存器消费在 B8/P64 没有观察到额外净收益。此前约 1.4× 降到约 1.2×，有一项明确的公共变化：OpenMP 修复也显著加速了三阶段 Base，CPU-native 自身没有变慢。

## 1. 之前的 1.4× 去了哪里

同一生产 native 源码/.so、同样隔离与 ACTIVE 的历史 B8/P64 记录：

|运行时|Base μs|FuseRow1 μs|直接配对收益|
|---|---:|---:|---:|
|gomp|145.130|104.971|1.383×|
|iomp|115.497|97.177|1.179×|
|最新固定 P64 batch 扫描，iomp|114.677|94.591|1.215×|

Base 从145.1降到115.5，Fuse从105.0降到97.2；缩小的是两者差距。三个 region 的 Base 从公共 runtime 修复中获益更多，不能把这部分重新算成 CPU-native 的设计收益。

已有 P64/BMM 后微诊断中，空 parallel region 从19.185降至7.661 μs；Base 的热回放从93.549降到76.810，Fuse从51.424降到44.356 μs。空 region 没有 KDA 数学/state I/O，直接支持启动/结束成本降低。旧/新 runtime 是独立进程，热回放也不代替服务时间，不能把两个额外 region 的微时钟差值直接当作已独立量出的服务差值。

更早 20261203 报告的 B8 为171.804/122.381 μs、1.3715×；当时是排序 CPU 绑定、runtime default 等待、无宿主隔离，另有22.2%的最大A/A。该记录与上面的相同 native/隔离运行时对照分别保存，未混作同一来源。全部路径与范围见 historical_context.json。

## 2. 当前三项设计的直接净效果

这次仅测 B8/P64、L128/O64、H32/D128，iomp ACTIVE，S3 prefill，沿用全部 SMT 兄弟预留、均衡交错绑核和严格隔离。生产参考及三项反事实在同一模型进程里执行。普通反事实不启用细粒度时钟。

|相邻反事实|基线 μs|候选 μs|配对节省 μs|配对收益|最大A/A|
|---|---:|---:|---:|---:|---:|
|Base → HeadStaged：preparation 4→1|124.934|121.227|+3.559|1.029×|1.098%|
|HeadStaged → FuseTile：3 region→1|120.777|105.459|+15.128|1.143×|0.885%|
|FuseTile → FuseRow1：tile→寄存器行|104.565|105.339|−1.026|0.990×|0.942%|

配对节省为三组 [(A1+A2)/2−C] 的中位数，配对收益为三组 [(A1+A2)/(2C)] 的中位数。两列独立绝对中位数的差与比值不必等于直接配对统计。不跨三行相乘、相加重造总收益。

HeadStaged 保留三个 region、BF16 qkv/core 中间边界和原 tile32，只将 recurrence 分派改为每 head 一项，prepare 从四次变一次。B8/P64 下，各 worker 的 state/head 归属与 Base 相同。该净效果也含FTZ和循环控制从每tile一次改为每head一次，不能把3.559全称为纯gate计算时间。

FuseTile 保持 preparation一次与四个tile32，只融合conv→prepare→consume→norm，消除两个额外region和qkv/core的跨阶段消费。此行是同步、缓存消费和BF16中间处理共同的净效果，未将15.128硬分成各自独立的us。

FuseRow1 最后把 tile32 换成逐行驻留。约1 μs差值与本轮约1%的描述性波动接近；结果支持“没有兑现额外消费收益”，不把它夸大为稳定的大幅回退。

诊断生成独立 .so，因此普通反事实虽然关闭时钟，仍有额外模式/记录分支和代码布局差异。本轮生产 .so 参考为119.841/101.540 μs、1.180×；诊断 endpoint 的绝对值约高4–5 μs。参考也有外层调用计时wrapper。上述反事实只解释当前机制，不替换上一轮无这些探针的114.677/94.591 μs论文主数据。

## 3. 剩余成本：调用路径很大，preparation 本身很小

单独带时钟的一组 BaseTimed/FuseTimed，按整个 batch step 计；这里保留插桩成本：

|完整调用的可加分区|BaseTimed μs|FuseTimed μs|
|---|---:|---:|
|Python route，含缓存键/索引处理/外层wrapper|31.449|31.834|
|torch.ops/C10 入口与返回，C++ body 之外|21.560|21.648|
|C++ body，含所有parallel region|89.009|61.452|
|完整operator|142.017|114.934|

约53 μs在C++本体之外，两种设计几乎相同；优化算术和state消费不会自动去掉它。无内部时钟的生产参考，Python route 仍是30.824/30.240 μs，说明这项不是完全由内部phase计时产生。torch.ops/C10分区包含参数转换、dispatcher和Python torch.ops入口，不能全叫纯C++执行，也不能全叫malloc/free。

带时钟的每worker平均工作量如下；64个worker每人四个head。它们不是wall-time的可加关键路径：

|worker phase均值|BaseTimed μs|FuseTimed μs|
|---|---:|---:|
|conv|10.331|9.273|
|preparation|7.836|2.333|
|consume|27.908|30.525|
|norm|2.368|1.202|

prepare调用数确实从1024降为256。四倍去重对应的是一个本来就较短的阶段，不能推出整个kernel四倍提速。consume占C++工作的大头，但当前行消费未比tile取得净优势。

FuseTimed region为55.375 μs，最早worker到场1.883、最晚3.533，最后工作结束到region返回1.686 μs。最晚到场期间已有worker在计算，不能把3.533全部算成串行纯派发。所有有记录的region均为相同64个worker TID、CPU顺序正确，没有重建worker或新增head内barrier的证据。C++ region之外约6 μs含输入检查及诊断记录初始化，不能作为生产参数检查的独立耗时。

## 4. 寄存器消费为什么不能按省字节直接估收益

Base 对每个 state 元素也只从 state 读取一次、写回一次。tile32的额外遍历发生在固定16KiB栈scratch；逐行方案省的是这部分较热的缓存读写，而非再次省掉完整state的DRAM I/O。B8/P64下三个阶段还是同一head owner，不能把阶段融合表述成消除了整个state的跨worker搬运。

生产 .so 反汇编另确认了一项实际寄存器压力：q/k/a各8个向量，加8个live state向量已经需要32个ZMM，还需要归约临时量。编译器只常驻21个operand向量，把最后三个q向量放到栈上：

- d534/d53e/d548 保存到 rbp−0x1170、−0x11b0、−0x11f0；
- d6c8/d6d2/d6dc 每行readout再次用这些栈操作数；
- state行本身仍由8个ZMM驻留，未出现整行state spill；
- 三个64B向量×128行=24KiB/head，B8为6MiB逻辑栈加载，反复读取同三条cache line；不是DRAM字节，也不代表相比Base新增6MiB总流量。

每行还串联8个prediction FMA→水平归约→delta→更新→8个readout FMA→水平归约。减少scratch访问同时带来寄存器压力和较长的行内依赖链。净对照已显示这部分无收益，但未独立量出q spill或依赖链的各自us，不能把−1.026全部扣给它们。

证据为 production_fused_assembly.txt 和 assembly_notes.json。q spill是固定栈读写，不是临时Tensor的申请/释放。

Whole-head分派还引入一个小batch限制：B1只有32项任务，P64中最多32个worker计算state；Base可按V32分成128项。B≥2覆盖64worker。该代码约束解释为何不能把大batch的融合优势直接外推到B1；这次没有追加B1反事实，也未声称量出它的独立latency罚时。

## 5. 下一步最值得看的方向

先处理稳态调用路径：预建每层native调用上下文，减少每步固定元数据缓存键构造、buffer/索引处理和十几个Tensor参数的torch.ops/C10封装。它是当前明确且较大的公共成本。收益必须对Base/Fuse同样验收，不能只给候选开更短的计时边界。

如果继续深挖设计收益，重点应是消费阶段的寄存器分配、行间指令重叠和小batch任务粒度，而不是假定“省了tile字节就应有明显带宽收益”。当前未直接启用新消费候选，没有修改生产kernel来追求更大的比值。

## 执行与保存

一次模型加载，20预热+33主请求，2079个主DECODE step，模型加载/预热/采样段370.8秒；生产参考/phase各一组A/C/A，三项反事实各三组。没有重复block、额外batch/core扫描、A/A重跑或删样本。

六个诊断模式在同一真实B8 fixture、fresh state下与生产Base的output、conv/recurrent state逐位一致且有限，workspace稳态增长为零。全部服务输入/输出token IDs相同，真实batch/步数/cache通过，主decode workspace及pool增长为零。外部userspace overlap最大0；宿主affinity和容器设置恢复，无残留模型，锁和30000端口释放。

所有构建、功能检查、测量、反汇编与统计在Docker。production decode.cpp/.so SHA未变。分支research/amx-kda-decode-design-cost-20261208，实验代码提交7ce0314f53；db5c00dedc及后续结果提交扩展已有样本导出，没有重采性能。本轮未push。

counterfactuals.csv/JSON及counterfactual_pairs.csv保存直接配对；profiles.json、call_boundaries.json保存分段；historical_context.json、assembly_notes.json保存来源与指令事实；numerical_validation.json、provenance.json、final_sanity.json和raw_manifest.json/raw_p64.tar.gz保存完整验收与原始记录。

Docker内复算：

```sh
/opt/.venv/bin/python research/kda_system/bench/diagnose_decode_design.py \
  --run research/kda_system/runs/decode_design_cost_20261208/p64 \
  --dest research/kda_system/results/decode_design_cost_20261208 \
  --source-commit 7ce0314f53
```
