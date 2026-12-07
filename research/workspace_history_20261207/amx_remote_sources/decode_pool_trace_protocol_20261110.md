# Dedicated KDA pool：线程身份与transition控制

2026-11-10。以下是机制控制协议，不是已测结论。`kda_flow_pool.inc` 已实现独立std::thread executor，未在本子任务编译或benchmark。

## 接口及生命周期

- `run_tasks(int workers,int64_t tasks,const std::function<void(int64_t)>& fn)`：支持1/4/8/16/32/64；worker=1保留caller串行路径。多线程pool从显式OMP_PLACES选择CPU，按本机三个物理域交错自己的线程；不会改变caller affinity或Torch/OpenMP全局team。
- `mapping(workers)` 返回`[worker_id,requested_cpu,actual_cpu,affinity_count,linux_tid]`。通过实际pool job采集，初始化与每次mapping都会验证专属worker单CPU绑定。
- `setup_ns(workers)` 返回初次thread构造与affinity验证耗时；cold first call另外包含parser/registry等成本，须单独报告。
- 初始化等待所有worker绑定成功；任务使用condvar与generation，静态连续任务范围，caller等待全部worker完成。多个caller通过全局dispatch互斥，pool内也保护任务生命周期。
- worker持有ScopedFTZ直到线程退出；task异常捕获并传回caller，其他worker停止领取剩余任务，caller等全部worker确认后再抛出。异常期间state可能已部分更新，不提供事务rollback。
- 正常析构停止并join全部专属threads。OMP_PLACES在成功构造pool后被冻结；变更需要新进程。禁止从pool worker递归提交。

## 快照控制

使用一个不进入正式latency统计的trace run。先lazy创建pool8并记录mapping，再执行两个模式。两模式都有已创建且空闲的相同pool，避免将新增std::thread数量混入transition机制。

### A. OpenMP小team

1. 执行P64 region，记录该region每个OMP worker的Linux TID、CPU与affinitycount；region返回后记录`/proc/self/task`的TID集合。
2. 执行现有OMP KDA8。记录其参与worker TID，返回后再次记录process task集合。
3. 再执行P64 region，记录每个OMP worker TID与返回后的process task集合。

参与线程身份应在实际region内写预分配trace数组。若暂时只能单独调用mapping probe，P64与8 probes必须放在各阶段相同team状态下；此trace仍与正式timing分开。

退休与重建的直接判据是：原P64参与者在small-team之后从process task集合消失，并且后续P64参与者出现新TID。仅仅P64和8的参与者集合不同，不能证明旧threads退休；它们也可能只是被保留且暂未参与。不要把stage mapping推断写成实测生命周期。

### B. Dedicated pool

1. 记录已创建pool8的mapping，再执行P64 region并记录OMP参与TID与process task集合。
2. 执行pool版KDA8，通过pool mapping记录同一组std::thread TID与绑定；记录process task集合。
3. 再执行P64 region，记录OMP参与者与pool mapping。

预期可验证的现象是：pool8前后TID保持不变，P64前后参与TID也保持不变，KDA阶段没有对GOMP执行num_threads(8)缩队。若有其他model/background threads变化，使用具体OMP/pool身份追踪，而不是只用全进程线程数归因。

至少保存：`mode,stage,pool_tids,omp_tids,process_tids,actual_cpus,affinitycounts,new_omp_tids,missing_old_omp_tids`。caller TID在OMP两个team中均存在，应从“worker退休数”中排除。

## 正式配对计时

pool warmup/setup在计时之外并单独留receipt。每一次调用都执行相同P64前驱，再测：

- KDA自身wall；
- KDA + 后继P64 region的连续cycle wall。

基线、现有OMP小team、dedicated pool采用相同QKV/g/beta/state reset、rows128/style0算术、fresh-empty/invalid-zero输出、physical CPU allocation。不要把独立阶段medians相减生成pool收益。保存A/A与交错A/B原始周期。

线程身份trace、warm stable-token correctness、长时间state continuation、invalid slots与constructor failure属于不同验证边界。setup cost须计入冷启动，并明确steady-state使用已驻留pool；不把startup免费化。
