# S1/S2 实际head owner均衡修补

源码审计发现，paper_clean的S1/S2调用kda_head_reuse(pv1, scope0)。execute先将所有worker按domain/CPU编号排序，再分配team。P64、B1、H32时只有排序后的前32个team实际执行head，实际域分布22/10/0；runtime记录的OMP前32线程11/11/10并不能证明实际head owner均衡。

固定P64的S3使用全部64个计算worker，Shared policy4使用全部64个预算lane，本轮S3/Shared裁决不改变。

修补仅在独立命名空间的公共graph中，将S1(C32/W1/pv1)与S2(C32/W8/pv1)改为已有kda_budget_team policy1的W1/W8入口。它直接以tid执行head task，实际活跃的32个owner继承既定轮询绑定，11/11/10。数学prepare/consume内核与工作量保持当前实现；调度元数据和同步入口的变化纳入kernel计时，不将新入口称为只改变CPU编号。

全部对照使用同一个新公共graph及其workspace，G/S3/S64/Shared仍调用原来的冻结native core。新的graph/插件/runner与二进制独立保存，原paper_clean及已接受实验不修改。正式消融前用全部六长度capture做新旧graph逐字节输出/conv state/recurrent state对比，并以profile的prepare/consume chunk计数确认实际32个owner及其物理域分布。

后续P80静态S3也需要以实际team任务分布复核；本轮优先矩阵仅固定P64，不把OMP线程池绑定推断成所有kernel的实际任务分配。
