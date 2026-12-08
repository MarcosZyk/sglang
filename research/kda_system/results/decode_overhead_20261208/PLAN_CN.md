# B8 decode 额外耗时的定量诊断

目标是解释P48/P80相对正常P64多出的latency，并用可计时的机制移除对照核实因果。沿用原CPU顺序、physical+SMT reservation、ACTIVE、原生产decode .so和真实B8 fixture。全部构建、执行与分析在Docker。

实际范围：P48/P64/P80各一个无模型微诊断进程，每算法/路径128个交错生产native样本，初始化8次预先排除；每操作/路径另16次worker分段采样。无replicate block。路径为连续稳态KDA、BMM→KDA和固定外层team内master执行BMM→KDA；同时计BMM、KDA及完整组合。空parallel region区分线程运行时和state/计算成本。

微诊断已测到P48/P80入口开销，但其state较热，不能代替服务绝对时延。因此只追加P48/P80两档真实服务，各一次模型加载、四个预热请求、一组A/C/A、每臂一次B8/L128/O64请求。A=FuseRow1，C=相同算法的guarded BMM反事实。P64已有正常服务结果及本次微诊断，不再新增P64模型加载。

服务只在Layer1记录worker入口/工作/返回时钟，时钟报告在model timer结束后导出。输入、数学、CPU映射与kernel边界一致，BMM时间另外保留；不能用计时外probe隐藏运行时成本。守住数值、workspace、隔离与前后清理要求，预算微进程600秒/档、服务900秒/档。

停止条件已满足：真实服务P48/P80的operator差值分别159/1380 μs，其中parallel入口解释155/1373 μs（97.3%/99.5%），worker工作时间基本不变；空region独立复现。没有扩大负载或重复论文矩阵。guarded BMM在P48使完整组合更慢，在P80更快，作为原因证据保存，不当作通用生产优化。

首次服务scope配置失败发生在模型加载前，失败与恢复归档；没有以A/A门禁删样本或重测。详见REPORT_CN.md和execution_notes.json。
