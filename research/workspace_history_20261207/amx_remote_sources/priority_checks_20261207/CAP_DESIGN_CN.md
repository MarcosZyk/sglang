# 有效线程裁剪预备方案

只有最新代码的正式 B1/B4 核数扫描确认 B1 仍退化时才启用验证，不改变此前完成的 kernel 或任何旧 so。

唯一 native 计算区修改是 whole-head (mode=2) OpenMP region 增加 num_threads(min(P, B*H))；B1 上多于32的线程不参与该 region，B4 上32/48/64/80预算均保持完整团队。所有卷积、gate、state、norm计算和数值边界保持一致。源码基于 paper_clean 的 frozen_native decode.cpp，独立命名空间 kda_decode_capped_20261207。

准备代码不表示已证明有效，更不表示已合入主方案。已有独立builder/plugin/runner/validator；仍需触发后实际编译、数值对照与默认FuseRow1→Capped直接配对，才能报告收益。

触发条件预先固定：最新三block扫描中，某P>32档位B1 FuseRow1相对32核GM<0.98，且三个block均退化。对每个满足条件的P进行三独立加载，每加载B1/B4各3组A/C/A、每臂3cohort；B4是同预算、任务数充足的控制。两臂共享原decode_route的常量cache和输出buffer，公共Python路由开销一致。验证在每个真实Layer1投影输入capture上做64次recurrent replay，并逐步检查输出与两类state逐位一致；实际生成token由serving主样本另做全量核验。此重放不冒充64份不同的投影输入。
