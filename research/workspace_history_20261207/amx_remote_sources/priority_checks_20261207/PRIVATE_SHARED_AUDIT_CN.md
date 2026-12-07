# Private/Shared 历史结论审计（主结果待采集）

历史 intra_head_allocation_fix_20261202/analyze.py 明确标注 derived_A8_to_T8 的 method 为 “ratio of two paired contrasts against A1 within each process; not a direct A8/T8 pair”。因此不能将推导的约1.09×作为当前 S3→Shared 的直接证据。

历史 serving 是8192输入/32输出，但实际执行两次4K EXTEND；本轮是8192单次EXTEND、生成1 token、prefix=0。旧A/A超过5%，本轮采用新工程和整物理核隔离，不能混合口径。

当前 frozen kda_head_reuse 中旧T8入口仍是 pv2/W8/scope0/prep_mode0：domain-paired team、rank交错准备chunk、per-team barrier、双槽Prepared，末尾再有head-completion barrier。scope1才是global共享。把T8称为“naive global-barrier shared”并以此解释新policy4获益，没有源码依据。

policy4同样使用per-head barrier和双槽；它采用预算感知lane/worker映射，准备和消费在固定worker内交替，默认P64为两lane/head。准备循环从lane.rank开始、按lane.members递增，所以W8/pv2时两个worker各准备4个不同chunk，再分别消费全部8个chunk的64-row value分片。因此当前policy4的preparation和consume均有64个计算worker，不是“32个准备worker→64个消费worker”的全局两阶段分工；它既消除重复输入读取，也消除重复preparation计算。它与旧T8的线程/head映射与同步位置不同。若要归因差异，必须在相同几何、最新二进制上观察真实stage与wait数据；不能只按private/shared标签归因。

policy4只在每个window准备完成、消费开始之前做一次per-head barrier。双槽允许较快成员在较慢成员消费前一窗口时准备后一窗口，并保障槽位复用安全；不能称作全局barrier。源码位置为冻结generated_team/adaptive.cpp的private_lanes分配和policy4循环（prepare按rank分chunk、consume按value分片）。

本轮六长度S3→Shared正式同进程直接配对用于裁决；S1/S2/S3/Shared/T8最新capture重放可作为阶段诊断，不能把诊断replay填进serving主收益表。
