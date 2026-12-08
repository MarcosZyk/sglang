# 当前 decode 设计的收益与成本诊断

状态：完成。一次模型加载、53请求、2079主DECODE步，加载/预热/采样段370.8秒。六模式数值、输入/输出、workspace、绑核、隔离与恢复通过。按停止条件结束，未扩测；结果见 [REPORT_CN.md](REPORT_CN.md)。

只使用最新 B8/P64、L128/O64、H32/D128、iomp ACTIVE、S3 和既有严格隔离/逐核绑定。一次模型加载；生产 Base/Fuse 参考一组 A/C/A，三个相邻反事实各三组 A/C/A，带时钟的 Base/Fuse 一组 A/C/A。每臂一次请求、63 个 DECODE 步，共20预热+33主请求=53请求，2079主DECODE步；预计6–8分钟，硬上限1200秒。完成后停止，不扩batch/核数，不因A/A波动重跑。

HeadStaged 保留三个 parallel region、BF16 qkv/core 中间边界和 tile32，只把 recurrence 改成 whole-head task，preparation 从每head四次减到一次。B8/P64 静态映射中与 Base 的每核 state/head 分工完全相同，FTZ和循环控制由每tile一次降为每head一次也计入该对照。FuseTile 再合并成一个 region，保持四个tile32及两处BF16舍入；该对照量同步与中间buffer消费的净效果。FuseRow1 最后用逐行寄存器消费替代tile32，量这部分独立净效果。对照收益不跨对照相乘。

诊断生成独立 build/native/decode_design，不修改 production native/decode.cpp/.so。普通对照关闭细粒度时钟；BaseTimed/FuseTimed 记录 C++ body、各 parallel region、worker 到场/完成和 conv/preparation/consume/norm。worker均值不是wall-time可加分区，最晚到场时间含早到worker计算重叠；带时钟值不覆盖论文表。功能检查复用真实B8 fixture，全部六个诊断模式与生产Base在fresh state下逐位一致，workspace稳态增长为零。所有构建、检查、采样与分析在Docker，结束恢复并保存全部原始记录。
