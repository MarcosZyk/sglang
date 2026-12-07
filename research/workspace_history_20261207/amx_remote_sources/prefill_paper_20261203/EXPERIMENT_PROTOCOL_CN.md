# Prefill 论文实验口径

固定64个物理核、B1、同一A3B BF16模型及CPU列表。输入为1024/2048/4096/8192/16384/32768 tokens；每档单次EXTEND，prefix=0，禁用请求缓存，仅输出首token。输入来自固定ServeGen文本的前缀与循环续接；保存每档完整input IDs与SHA，所有arm逐位相同。

|Arm|chunk C|value workers|window W|用途|
|---|---:|---:|---:|---|
|G|64|GPU-flow CPU网格|分阶段全序列|当前CPU迁移基线|
|S64|64|1|1|固定C64的算法/实现控制|
|S1|32|1|1|串行head、直接三角求解、即时readout/state|
|S2|32|1|8|连续窗口准备/消费|
|S3|32|2|8|private准备复制、value行分区|

所有路径保持64线程和相同允许CPU集合；B1/H32时，S1/S2/S64的core有32个head-owner任务，S3的value切分有64个任务。中间消融的活跃计算任务数不同属于设计变化，不能表述成每个阶段都让64核满载。

主对照G→S3。三步消融G→S1、S1→S2、S2→S3；补充G→S64、S64→S1。W8保持逐chunk的state打包/衰减/更新次数，仅通过连续消费减少preparation的缓存干扰；不能将此消融描述为state逻辑I/O字节数除以W。全部使用同样六个长度并在三个计时层次出表。GPU-flow是CPU代码，没有实际GPU时延；第一步包括C改变和相应微内核，固定C64对照单列。

三个独立模型加载，各长度和各arm预热两次；3轮中随机化长度/对照组合，每组A/C/A连续完成。总计972主请求、324配对组；pilot与主加载的预热独立保存。每个请求检查实际一次EXTEND、tokens=L、B1、20次全模型KDA调用、无DECODE、无scratch新增扩容或激活池miss。

kernel计时为decoder layer1的recurrence core，排除gate、卷积和projection；layer计时为同一完整decoder层，含MoE；model计时为完整同步model.forward，含embedding、decoder和logits处理。TTFT额外保存请求提交到首token的时延。主数据在同一真实请求内获得；相同轻量计时在所有arm启用。

每组三个样本中，两baseline均值除candidate；每次加载内取3组比值中位数，再对3加载取几何平均。报告各arm毫秒数、比值、3加载min/max和最大A/A。最大A/A≤5%为既定收益门槛；超门槛项保留全部慢样本并标为诊断。min/max是进程范围，未宣称置信区间。不同消融对照的比值不相乘构造总体收益。

pilot保存每个长度的真实layer1 operator输入，主计时不捕获大tensor。新wrapper的G/S1/S2/S3与冻结three-step operator逐位比对，S1/S2/S3逐位互校；G↔S1/S64按此前NRMS<3%核对output和活动state，保留误差，不用inactive slots稀释误差。首token跨arm一致性按长度保存；它不等价于跨算法所有hidden tensor、MoE routing逐位一致。

原有prefill原生微内核保持冻结，新C++wrapper仅增加命名空间与S64分发。所有arm共享允许32K单次prefill的MoE预分配、激活池、CPU/GEMM和服务设置；OpenMP等待策略沿用现有服务运行时默认值，实际worker记录中保存。固定affinity不代表独占CPU，不修改host频率/kernel/NUMA设置。所有构建、数值、计时、统计和绘图在Docker；host仅SSH、传输和pipeline lock、暂停/恢复amx-explore。
