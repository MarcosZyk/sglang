# Prefill trend v1 隔离失败与前向修复

2026-12-07 UTC：prefill_trend_v1 从1796644699.525开始隔离；守护在1796646368.700的审计发现10个新出现的根cpuset用户线程覆盖全部预留核，1796646400.963已完整恢复宿主与容器。它们不在刚完成的线程快照中，属于动态线程出现与巡检之间的竞态；不是可豁免的PF_EXITING或僵尸线程。没有停止或禁用宿主服务。

原客户端只在加载边界检查guard，load0直到1796647983.135才结束；因此整组495主请求以及后续数值结果只作失败诊断，不能用于正式结果，即使数值通过、median A/A低。完整raw、帧和错误保存在evidence/prefill_trend_v1；不筛选“看起来干净”的前半段。

前向修复：
- run_serving_guarded.py在原冻结客户端外增加200ms持续guard，并在启动/HTTP请求边界检查；失去隔离会终止自己的server进程组。底层计算、原始客户端和严格isolation_control不改。
- run_campaign_guarded.py在每个数值阶段前后检查guard；audit_session核验每加载guard receipt和SHA。
- 新包装器run_isolated_guarded.sh将MSR docker-exec置于独立进程组，清理时结束这个组，防止helper已退出后CLI仍挂住。
- profile/runtime在native计时窗口外检查guard；保留旧实验与旧包装器，不改写失败证据。
- 新正式尝试使用prefill_trend_v2，重新完成三加载；不与v1样本拼接。
- 守护持续检查fatal/restored标记；超过60秒没有新的隔离审计帧也视为失联。Docker故障注入验证session_error/restored两种标记均会终止真实测试server进程，缺少ready和过期心跳会被拒绝。不会把巡检到的覆盖记录抹掉或自动豁免。

六长度adjudication_v3已完成全程隔离与恢复审计，与这次失败无关；继续保留该正式结果。完整EXP-1～5矩阵仍未完成。
