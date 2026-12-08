# 三个 decode workload 差异的定量核实（已完成）

问题仅限 B2/P64 收益峰值、B8/P48 不优于 P32、B16/P64 收益下降。先复核已有 C++ 主表、任务数和硬件，再做三个隔离微进程：P64 的 B2/B8/B16、P32/P48 的 B8，记录 steady 与真实 shape 前置 BMM 的生产/probe/empty C++ 时钟，每条件 8 次固定预热、24 条记录，单轮交错。复用现有 decode_cost 独立库，region 边界和每 worker 仅入口/结束两次时钟，不逐 head/逐 phase 计时；生产源码和 .so 不变。

微诊断复现 P48 的 BMM 后派发损失：工作段减少约 9.5 μs，关键 worker 入口增加约 25.9 μs；空 region 与生产 kernel 的 BMM 后增量均约 28.3 μs，worker 未重建。但热 state 回放明显快于主表服务时延，不能直接解释 B16 的真实比例。因此只补一个 P64 微进程，在计时外仅清 recurrent state；另补一次 P64 真实模型加载，B2/B8/B16 各一组诊断 A/C/A。没有再扫其他核数或重复加载。

最终四个微进程、1872 条记录、16 项逐位数值检查；一次真实模型加载、12 个预热和 9 个主请求、567 个主 DECODE batch 步。全部 Docker 内构建/检查/采样/统计，iomp ACTIVE，全部 SMT 兄弟预留、worker 单 CPU 绑定、服务辅助核独立，外部 userspace overlap 为 0，隔离完整恢复。无自动重跑、repeat block、逐步扩矩阵。

B2 是整 head 任务数恰好等于 P64 的并行度拐点。B16 的 Native worker 工作占比达到约 93%，固定 region 节省被工作增长稀释；冷 state 对照支持缓存驻留影响，但不作精确 miss/带宽归因。P48 数据有可复现的 team 派发原因，运行效率仍可优化。

[REPORT_CN.md](REPORT_CN.md) 与 CSV、来源、原始归档、最终验收保存全部证据。带探针与热回放均只作诊断，论文主表不变。三个 decode snapshot 留在 AMX ignored runs 并记录 SHA，未使用 prefill snapshot、重复临时汇总副本和一次性脚本已清理。问题已回答，不追加实验。
