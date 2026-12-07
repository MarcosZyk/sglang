# 论文实验待办

这是之前论文 review 的研究需求，不是通用实验执行标准，也不是本次自动运行清单。当前优先级、范围和采样数量只由当前任务与 EXPERIMENT_STANDARD_CN.md 决定。原始 review 保存在 Git 的清理前提交中。

1. EXP-1：V7 GPU-flow、B1/8K、unchunked 同口径 Layer 1 与 recurrence 阶段分解。矩阵逆的纯计算和 inter 系数准备需分别标明；中间 V materialization 的字节量与计时边界需一致。已完成的工程/功能核验不代替缺失的性能分解。
2. EXP-2：P64、B1、1K/2K/4K/8K/16K/32K 的 G→S3 prefill kernel/layer/model/TTFT 主收益及 KDA 占比。旧主表有环境噪声问题；用户停止的长输入探索不能冒充完整新主表。
3. EXP-3：同负载的 G→S2、S2→S3 直接消融，以及 S64/S1/S2 与 S3/Shared 关系。S3→Shared 六长度裁决已经完成；Shared 不在所有负载胜出。禁止用其他对照相乘补出 G→S2。停止前完成的数据按 results/README_CN.md 的范围使用。
4. EXP-4：P64、decode B1/2/4/8/16 的 Base→FuseRow1 完整算子与 Layer 1。采用已准备的不同 prompt，排除重复 prompt 造成 MoE 专家塌缩；主请求内部有效 DECODE 步均值即可。额外冷缓存、等待策略或 L1 诊断只为当前明确问题执行；不自动加 decode 消融，不使用未验证的 Team64/capped 路径。
5. EXP-5：固定代表负载，P32/48/64/80 各一轮核数扫描。Prefill 核预算与 value 任务分配相匹配；decode 实际 BH 任务数要报告，不能把 B1 的 32 个 head 任务宣称为用满 80 核。不同核数加载之间的比较明确标注。

公共底线：Docker、物理核及 SMT 兄弟预留、均衡 worker 顺序、显式 OpenMP 环境、输入/执行几何核验、输出和状态数值验证、零稳态 workspace 扩容和 pool miss、同进程直接配对、完整原始样本和前后环境恢复。A/A 是描述性信息，不作为自动复跑门禁。FP32 short-conv、activation pool 和 MoE workspace 两端相同。

本次任务为标准简化与代码清理。性能实验保持停止；以上待办不自动排队。
