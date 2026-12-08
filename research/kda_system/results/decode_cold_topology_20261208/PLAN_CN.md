# Decode kernel 论文冷缓存数据

问题：在固定P64的B1/2/4/8/16和固定B8的P32/48/64/80下，GPU设计Base与CPU Native FuseRow1的完整C++ kernel延迟如何变化，是否存在未解释的异常点。

共8个不同点，P64/B8共享。每核数一个独立模型进程，每负载默认3组A/C/A，每臂一个128-token输入/O64请求，首个EXTEND排除，63个实际DECODE步均值。没有多加载、多block或自动A/A重跑。P64预算1200秒，其余600秒；清理恢复不通过则不列为有效数据。

Base保持GPU的4个value32 tile/head与三阶段；Native整head行计算融合。两者共用逐kernel cold_all、同一投影/状态/常量范围与C++时钟。每次flush排除在C++计时外，保留kernel真实的参数检查与fork/join。Python/C10 bridge、前置projection和flush均不属于该kernel指标；外层包含flush的时钟不当作serving数据。

共同工程修复：前置gate BMM使用同一份固定形状AMX projection，以维持P个worker，避免oneDNN对形状选择44→48等team切换。持久packed weight与输出buffer在warmup初始化；真实模型每个batch的20个gate模块都与原oneDNN逐位核对，main中所有growth/miss为零。该修复同时用于Base与Native，不能算作Native设计的独立收益。projection+CPP的独立配对对照和OMPT证据见 ../dispatch_topology_20261208。

物理分组按用户提供的0–39/40–79/80–119：优先后两组，每组最多32个计算核；P32单组，P48/P64均分，P80前组16核的worker编号排最后。所有SMT兄弟预留，helper/background用计算核最少组，记录实际CPU计划与恢复。

理论参考：Native关键worker最多ceil(32B/P)个head，Base recurrence最多ceil(128B/P)个tile。B8/P32、48、64、80分别为8/6/4/4个head、32/22/16/13个tile。P64→80不能要求Native严格继续下降。固定开销与临界任务数共同决定延迟；相对加速比无需随B或P单调。

保存全部样本、输入/输出标识、数值与workspace检查、源码/二进制及隔离记录。A/A描述统计不删样本、不自动重跑。发现实际异常时用关键路径、任务分配与环境证据解释；修复后只补受影响点。图表不选优、不调整数据去贴理论曲线。当前状态：四组有效采样、逐样本核验和恢复验收完成。主表 publication_accepted=true，范围为完整冷缓存 C++ kernel均值与直接收益；4个孤立尾部尖峰保留，具体原因未定位，敏感性最大影响0.094%，不作尾延迟宣称。最终结果见 REPORT_CN.md、verification.json。
