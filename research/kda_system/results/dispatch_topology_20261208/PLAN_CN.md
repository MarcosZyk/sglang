# Dispatch 与物理组拓扑探索

按用户补充的硬件事实使用物理组 0–39、40–79、80–119，后两组优先，每组最多32个计算核。P32在单后组，P48/P64分别24/24、32/32，P80再增加前组16核。辅助、background/IRQ尽量使用计算核最少的组；worker单逻辑核绑定，SMT兄弟一并预留。统一分配见 bench/cpu_plan.py，后两组交错编号，前组编号最后。

第一阶段为P48/B8，同一CPU集合比较 clustered/interleaved 编号与 hyper/dist barrier，每条件24个固定样本、8次预热，零模型加载。测真实shape/stride oneDNN BMM、逐调用冷数据的完整生产C++ kernel、每worker关键路径、空region及BMM+CPP之和。每进程预算300秒，无自动重跑和多block。

已测结论：dist在两种编号下都更慢，拒绝；clustered减少稳定空region成本，但增加实测kernel工作关键路径，不能以其偏慢Base夸大设计收益。首次clustered/hyper在隔离setup中遭遇cpuset EBUSY，无模型加载和样本，恢复通过；修复setup inventory刷新后只补该点，失败原始记录保留。

保留hot team MODE1、THREAD_LIMIT=2P只部分改善P48成本。增加OMPT短诊断，确认BMM实际请求44个worker，而后续KDA请求48个，且线程成员复用；空region约28–30us，稳定48-worker region约6us。后续linear及额外串行层级对照未解决真实team-size切换；最终公共AMX projection固定P→P，修复及全部定量证据见 REPAIR_NOTES_CN.md。OMPT/每worker时钟仅作诊断，不参与论文性能数。

用户追加目标是修复后完成两组论文kernel数据：P64、B=1/2/4/8/16，以及B8、P32/48/64/80，合计8个不同点。先用最少短点验证所选公共runtime配置，再每核数一个独立模型进程、每负载默认3组A/C/A、每臂一次O64请求，63个实际DECODE步取均值；逐kernel cold_all，冷缓存准备排除在C++时钟外。P64预算1200秒，其他配置600秒（含模型启动和flush的预算留余量）。

论文数据不启用OMPT、每worker/head计时或capture。核数比较跨进程，记录全部原始样本、A/A描述统计和完整清理恢复。针对异常只追加能区分具体解释的诊断，修复后只补受影响点，不强迫单调、不删不利样本。理论参考为Native关键worker最多ceil(32B/P)个head，Base recurrence最多ceil(128B/P)个tile；B8从P64到P80，Native都是4个head，不能预期严格继续下降。

代码与结果在独立分支，保留历史测量，不覆盖旧论文数据；不自动push。当前状态：派发修复、18次诊断的恢复与归档、四组正式kernel数据及逐样本核验均完成，主表见 ../decode_cold_topology_20261208/REPORT_CN.md。4个孤立尾部尖峰保留并记录未定位限制。
