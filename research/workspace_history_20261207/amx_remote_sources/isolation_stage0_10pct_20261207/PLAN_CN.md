# 整物理核隔离下的 Stage0 重测
用户授权将 A/A 硬门槛调整为 max≤10%，median 单独报告；保留原 max≤5%、median≤2% 判定，不改写历史结果。
本轮固定 P=64，8K G/S3、decode B1/B4 Base/FuseRow1，3次独立加载×5组A/C/A×5样本/臂，全部原始样本保留。
实际计算 worker 仍为原轮询的64个逻辑线程；预留64计算物理核+4服务物理核的全部SMT线程，共136逻辑线程，剩余52物理核用于宿主。
实验容器 amx-a3b-bench-isolated 使用原镜像及原容器 /opt/.venv 的只读挂载，workspace相同，SGLang源码SHA匹配；不修改原内核和原实验目录。
独立根分支 amxexperiment.slice 启用父/子 cpuset.cpu_exclusive=1；原两个AMX容器暂停，其他cpuset及用户线程限制到剩余CPU。不可迁移内核线程、managed IRQ例外记录。
隔离助手运行在Docker中，以root加入宿主cgroup namespace，先保存原设置，完成后自动恢复；wrapper退出/信号/超时触发恢复。PID复用按starttime校验；新线程的继承限制按原leader/cgroup范围解除并单独记录。
已完成的短暂隔离/恢复验证是功能证据，不作为收益数据。退出竞态及遗留僵尸进程的处理在Docker内通过7项回归和restore_smoke_v5实际验证；主采样仍检查可运行外部线程，未知活线程与持续根cgroup逃逸仍拒绝。stage0_v2完成一加载后在服务退出时中断，其225个主样本保留作诊断，不并入最终stage0_v4的重新三加载。stage0_v3在采样前因无init容器的遗留僵尸进程触发IPC清理拒绝；新容器加入--init，原镜像/venv不变，环境SHA与IPC预检通过。Stage0 publication_accepted仅表示这三个点的kernel/layer门禁通过，不表示EXP-1～5论文矩阵已完成。
