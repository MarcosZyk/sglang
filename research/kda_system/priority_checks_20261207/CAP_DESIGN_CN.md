# 有效线程裁剪预备方案

只有最新代码的正式 B1/B4 核数扫描确认 B1 仍退化时才启用验证，不改变此前完成的 kernel 或任何旧 so。

唯一 native 计算区修改是 whole-head (mode=2) OpenMP region 增加 num_threads(min(P, B*H))；B1 上多于32的线程不参与该 region，B4 上32/48/64/80预算均保持完整团队。所有卷积、gate、state、norm计算和数值边界保持一致。源码基于 paper_clean 的 frozen_native decode.cpp，独立命名空间 kda_decode_capped_20261207。

准备代码不表示已证明有效，更不表示已合入主方案。需独立编译/数值对照/默认FuseRow1→Capped直接配对后才能报告收益。
