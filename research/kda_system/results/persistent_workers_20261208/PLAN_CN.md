# 预创建并固定worker的最小验证

已完成，结果及一次无样本启动失败的处理见 [REPORT_CN.md](REPORT_CN.md)。实际 ELF 绑定已核实，48/64/80 核记录到的 worker 均保留，48/80 核真实服务恢复正常量级。

先尝试容器已有Intel libiomp5的可复用线程池，不改KDA算术或BMM并行算法。初始P-worker team由现有bind_ordered创建并固定CPU；小team退回的worker保持存活，后续再取回。OMP_NUM_THREADS/THREAD_LIMIT/MKL都=P，KMP_AFFINITY=disabled以使用显式native绑定，HOT_TEAMS_MODE=0使空闲线程回可复用池而不被单个hot team预留。

48核无模型功能检查已确认BMM前后48个原worker均存活、下一次KDA新增0；256个job、CPU顺序和单CPU mask通过。还需确认真实GOMP符号绑定归同一Intel runtime，而非两个独立pool。

必要性能范围：48/64/80各一个隔离微进程，与上次相同固定128样本；48/80各一次真实模型加载、一组Base/FuseRow1 A/C/A，B8/L128/O64、每臂63个DECODE。64仅短微诊断作回退参照，不加载模型。所有编译/功能/执行/数据分析在Docker，前后恢复原隔离状态。

计时保留BMM、完整KDA operator和组合，不能用计时外探测藏开销。Base/FuseRow1共享Intel runtime，运行时工程修复不计入算法设计收益；跨runtime绝对比较标注独立进程。预算微进程600秒/档、服务900秒/档。若worker重建归零、CPU/数学正确且真实BMM+KDA改善，则结束，不做重复block或其他负载矩阵。
