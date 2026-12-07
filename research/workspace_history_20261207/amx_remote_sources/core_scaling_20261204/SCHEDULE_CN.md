# 固定B1/H32时的任务几何

S3固定C32、pv2、private W8、scope0。原代码将worker按用户定义的cpu/40域及CPU编号排序，team_count=P/2，team t处理head t、t+team_count……。16K共有512个C32 chunk，每个head为64个W8窗口；改变P不改变C、W或各head的输入。

|预算P|两核team总数|有工作team数|最忙team处理head数|有工作worker数|
|---:|---:|---:|---:|---:|
|32|16|16|2|32|
|48|24|24|2|48|
|64|32|32|1|64|
|80|40|32|1|64|

只考虑每个head成本相同的任务几何，T_KDA(P)≈ceil(32/floor(P/2))×T_head(pv2,W8)，暂忽略同步、缓存和频率变化。相对32核的理想加速为32/48/64/80核对应1/1/2/2倍；这不是全模型的线性扩展模型。

48核时，8个team处理两个head，16个team处理一个head。因此从32到48不能按48/32推导关键路径下降；64核去掉了这个两head串行路径；80核仍只有32个有工作team。额外16个worker仍进入OpenMP区域，参加初始化及入口/出口同步，但不执行head消费任务；不能将预算80说成80个value worker。表中是循环任务数量，不是PMU利用率。

FuseRow1完整decode模式2使用schedule(static)并行32个whole-head job。32核即可同时覆盖32个head；48/64/80预算主要增加其他layer计算的worker。Base模式0的BV32 recurrence有32×4=128个job，其task数量不同。

SGLang真实worker按CPU编号排序，固定OMP_PLACES使用同一顺序。以下三域是原研究约定的cpu/40分组，本机OS只有一个NUMA节点，不能当成三个OS NUMA节点。

|P|请求CPU数在三域的分布|FuseRow1首32个worker分布|S3有工作worker在三域分布|
|---:|---|---|---|
|32|11/11/10|11/11/10|11/11/10|
|48|16/16/16|16/16/0|16/16/16|
|64|22/21/21|22/10/0|22/21/21|
|80|27/27/26|27/5/0|27/27/10|

增加预算会改变有工作线程的域分布，而不是单纯追加空闲核。这是解释实测的已知因素；没有PMU或带宽证据时，不能把所有时延变化归因于缓存或域分布。

head实现及build receipt见frozen_geometry，decode实现见frozen_inputs；SHA由analyze.py复核。主结果必须同时比较同核数A/C/A收益及candidate对32核的绝对时延缩放，不能把两者混用。
