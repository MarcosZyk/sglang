# 固定负载的 CPU 核数扫描

固定算法配置与输入，扫描32/48/64/80个物理核预算。全部项目程序、验证、统计及绘图在AMX Docker执行；Kimi-Linear-48B-A3B-Instruct、BF16、TP1。所有baseline与candidate均为同一AMX CPU上的实现；G表示GPU算法迁移到CPU的基线，不是GPU硬件时延。

## 负载选择

prefill选择此前64核下layer和model观测收益最高的B1/16384输入tokens，G→S3。S3固定C32/pv2/privateW8。16K输入由同一6843-token文本循环续接，全部input IDs与此前实验逐位相同。

decode选择此前64核下layer观测收益最高的B1/128输入、64输出tokens，Base→FuseRow1；prefill固定S3。此前decode kernel最高是B2，但B1与B2之差小于已有A/A波动；本轮按完整layer收益选B1，选择后不根据新测量重新挑负载。

这些是原64核数据中的观测最高值，原A/A未通过项仍是诊断，不宣称统计上确定的最佳负载。

## 执行与计时

每档核数三次独立模型加载，共12次主加载；每个replicate block随机排列四档加载顺序。Torch/OpenMP/MKL线程数与SGLang CPU集合在进程启动时固定；首次forward前核查实际worker映射并缓存，每次forward断言Torch线程数，不在model路径更改线程或亲和性。核查在model时钟之前，trace中的worker记录不表示每步重新现场探测；固定places的team重建验证另行保存。SGLang初始worker仍按CPU编号排序；显式OMP_PLACES使用同一顺序，OMP_PROC_BIND=true，OMP_THREAD_LIMIT=核数预算，避免OpenMP team缩扩后的新worker丢失绑定。OMP_WAIT_POLICY仍保持原实验的unset/runtime default。

每个核数、phase、arm预热两轮后，各执行三组baseline/candidate/baseline。所有主计时区间的持久workspace扩容计数为零：检查head/cw64 growth、pool misses、decode packs/workspace，不等同于所有malloc为零；decode prompt的EXTEND不在纯DECODE计时区间。只有线程数与对应CPU集合变化，native KDA代码、C/pv/W、输入、模型权重、MoE和容量设置固定；32/48/64/80均新测，没有拼接此前64核毫秒。

prefill kernel为选定layer1 recurrence core；layer为完整decoder layer1，含投影、norm、残差、MoE；model为同步完整model.forward。单次EXTEND、prefix=0、输出首token，无DECODE。

decode kernel为完整融合decode算子（conv/prepare/recurrence/gated norm及同步dispatch，排除投影），recurrence-only仍N/A；layer为同一decoder layer1。每请求63次纯DECODE，表中ms除以63给每步batch时延。

同核数配对加速：每加载三组比值取中位数，再跨三加载取几何平均。绝对ms独立取进程内中位数及跨加载中位数。对32核的扩展比：在同一个replicate block内，32核独立加载的同arm中位数除以该核数独立加载的中位数，再跨三个block取GM；它是跨进程、跨核数归一化，不是同核数A/C/A比值。范围为三个block的min/max，不是置信区间。

## 主结果

prefill的candidate kernel从32/48核的约35ms降到64/80核的约18.6ms，拐点符合两核team一次覆盖32个head的调度边界；80核没有继续缩短这一kernel。完整layer/model在80核仍更快，额外收益来自完整模型的综合执行，不能全部归因于KDA。

decode的candidate kernel观测最快在32核，48/64/80核未继续降时延。80核的同核数baseline→candidate比值更大，并不代表80核绝对更快：该核数下baseline本身也更慢。OMP区域规模和有任务worker的CPU分布同时变化，本轮没有PMU数据分离各因素。

以下为观测汇总；A/A未通过的单元只作诊断，相关标记和限制保留。

|Phase|核数|层次|Baseline ms|Candidate ms|同核数配对×|Candidate相对32核×|最大A/A|≤5%|
|---|---:|---|---:|---:|---:|---:|---:|---|
|prefill|32|Kernel|104.370907|34.982105|2.8225|1.0000|26.4%|未通过|
|prefill|32|Decoder layer 1|331.171112|258.481555|1.2777|1.0000|11.9%|未通过|
|prefill|32|Full model|9371.206685|7868.245508|1.1661|1.0000|7.1%|未通过|
|prefill|48|Kernel|73.452223|34.697529|2.0001|1.0308|14.3%|未通过|
|prefill|48|Decoder layer 1|230.021782|190.210736|1.1926|1.3603|10.1%|未通过|
|prefill|48|Full model|6947.041511|6191.156627|1.1280|1.2889|6.0%|未通过|
|prefill|64|Kernel|51.051306|18.535297|2.8349|1.9463|18.6%|未通过|
|prefill|64|Decoder layer 1|174.591441|150.381337|1.1792|1.7146|7.7%|未通过|
|prefill|64|Full model|5355.027094|4700.867781|1.1477|1.6684|4.4%|通过|
|prefill|80|Kernel|50.019540|18.684851|2.6183|1.9349|16.8%|未通过|
|prefill|80|Decoder layer 1|160.009759|129.962318|1.2589|2.0188|18.9%|未通过|
|prefill|80|Full model|4657.039815|4245.552181|1.1293|1.8918|7.1%|未通过|
|decode|32|Kernel|0.090610|0.070165|1.3018|1.0000|6.0%|未通过|
|decode|32|Decoder layer 1|1.497421|1.487080|1.0133|1.0000|4.4%|通过|
|decode|48|Kernel|0.098405|0.072660|1.3410|0.9655|3.8%|通过|
|decode|48|Decoder layer 1|1.407249|1.383460|1.0231|1.0668|13.3%|未通过|
|decode|64|Kernel|0.121480|0.082421|1.4657|0.8524|14.2%|未通过|
|decode|64|Decoder layer 1|1.530916|1.524636|1.0077|0.9770|7.6%|未通过|
|decode|80|Kernel|0.115559|0.078491|1.5434|0.8851|29.0%|未通过|
|decode|80|Decoder layer 1|1.415559|1.395575|1.0340|1.0430|8.0%|未通过|

## 绝对时延的观测最佳点

|Phase|层次|观测最快核数|Candidate ms|64→80时延降低|64→80同block缩放范围|
|---|---|---:|---:|---:|---:|
|prefill|Kernel|64|18.535297|-0.8%|0.986–1.005×|
|prefill|Decoder layer 1|80|129.962318|13.6%|1.157–1.213×|
|prefill|Full model|80|4245.552181|9.7%|1.103–1.163×|
|decode|Kernel|32|0.070165|4.8%|0.986–1.087×|
|decode|Decoder layer 1|48|1.383460|8.5%|1.019–1.115×|

观测最快按独立汇总candidate毫秒选择；64→80缩放按同replicate block配对，范围不是置信区间。以下A/A与未隔离负载限制仍适用，尤其不能把很小的差异认定为确定的最优核数。

共20个phase×核数×指标单元，**17个未通过最大A/A≤5%**。失败单元只作诊断；特别是小幅layer/model变化不能据此认定稳定有效。CPU集合固定且worker绑定已核查，但本机没有CPU隔离，pipeline lock不排除其他host负载。

## 扩展边界解释

B1/H32的S3有64个value任务；32核时每个两核team处理两个head，48核仍有八个team处理两个head，64核可一次覆盖。若假设每个head成本相同且忽略同步、缓存与频率变化，T_KDA(P)≈ceil(32/floor(P/2))×T_head，预测相对32核的理想加速是1/1/2/2倍，而不是按核数1/1.5/2/2.5倍线性扩展。80核仍只有64个value任务，且原实现按cpu/40域及CPU编号排序后分派head owner；额外16个worker仍进入OpenMP区域参加初始化和入口/出口同步，但不执行head消费任务。因此预算80不是80个有任务的value worker。

FuseRow1的B1只有32个whole-head任务。32核已能覆盖，48/64/80增加的worker主要服务投影、MoE及其他layer计算，kernel本身仍有32个head任务。Base的BV32 recurrence则有128个分片任务，因此两条路径对核数的亲和性不同，同核数设计收益会随核数变化。

以上为原代码任务几何的解释，不是PMU利用率或DRAM带宽测量，也不把所有layer/model变化归给KDA。CPU预算变化还会改变活跃worker在cpu/40域中的分布：例如FuseRow1首32个worker从32核预算的11/11/10变成80核预算的27/5/0；这些是研究分组，本机OS只有一个NUMA节点。具体调度见源码目录SCHEDULE_CN.md。运行依赖快照保存原native实现与SHA。

## 核查与交付

本轮216个主请求，72组A/C/A，108次prefill主forward、6804次纯decode主forward。输出IDs在同phase的全部arm、核数及主加载之间一致；相同输入SHA、实际worker数量和唯一物理核、原始时钟复算均核查通过。

pool_recreation_validation.json记录了四档team缩小再恢复的对照：手动绑定在重建后丢失CPU映射，固定OMP_PLACES四档全部通过；48/80完整服务随后核查。早期32/64静态pilot用于preflight，所有正式测量统一使用最终places配置。真实捕获prefill输入在四档核数下G/S3各自逐位一致，跨算法按原NRMS<3%口径通过；B1连续64步decode在normal/safe gate与FP32/BF16 history下跨核数逐位一致。数值与绑定记录见numerical_validation.json、binding_validation.json。

[数据CSV](core_scaling.csv) · [原始配对](paired.json) · [收益图](figures/core_gain.pdf) · [绝对时延图](figures/core_latency.pdf) · [相对32核扩展图](figures/core_scaling.pdf) · [核查](publication_check.json)。原始status、input IDs、layer/model traces、日志及IPC清理记录一并保存。captures/*.pt留在服务器，仅保存SHA。
