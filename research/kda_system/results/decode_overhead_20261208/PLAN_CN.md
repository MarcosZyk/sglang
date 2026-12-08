# B8 decode 额外耗时的定量诊断

目标是解释 P48/P80 相比正常 P64 多出的 latency。先做 P48/P64/P80 三个隔离微诊断进程，无完整模型加载。沿用原 CPU 顺序、physical+SMT reservation、ACTIVE、原生产 decode .so、真实 B8 fixture；每个进程一轮交错采样128次/路径，无 replicate block。计时同时保留 BMM、KDA 和完整 BMM→KDA，不能通过 timer 外探测隐藏运行时开销。

路径为连续稳态 KDA、BMM→KDA、固定外层 team 内 master 执行 BMM→KDA（诊断反事实）。用空 parallel region 和逐 worker 入口/工作/返回时钟区分线程运行时与有效计算。诊断 native arithmetic 必须与生产逐位一致；guarded BMM 单独记录数值误差。所有临时输出持久分配，主要 samples 使用原生产 .so，插桩数据分开保存。预计每档隔离设置/恢复约一分钟、采样几秒，预算600秒/档。

P48 已实测空 region 额外约121 μs、KDA 额外约129 μs；P64 的 BMM→KDA 增量很小。微诊断的 state 缓存较热，尚不能把原服务绝对时延逐项闭合。因此追加 P48/P64/P80 各一次真实模型加载、一组 A/C/A，直接对比 FuseRow1 与同算法的 guarded BMM 反事实，并读取同一层各 worker 的成本。只在目标 Layer1 插桩，时钟报告在 model timer 结束后转存，保留 BMM+KDA 总时间与数值检查。预算900秒/档，无 block 或扩负载。

停止条件：空 region 定量核实机制后，用真实服务分段和反事实闭合额外成本，即结束诊断。若微诊断不能复现服务中的异常，再仅补必要的真实服务分段样本，不自动重跑完整论文矩阵。
