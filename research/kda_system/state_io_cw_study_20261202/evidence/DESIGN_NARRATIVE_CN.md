# 可用于设计文档的窗口化消费叙述

当前消费对每个 chunk 维护 recurrent state：读取 FP32 state 并转换为 incoming GEMM 所需的 BF16布局，随后执行 state 衰减和 outgoing 累加。D128、每worker value宽度R64时，state为32KiB；每chunk最低FP32逻辑访问模型为160KiB，另有packed state访问。这些逻辑访问会由缓存层级服务，不能等同DRAM流量。

在已采集A3B layer1、4096tokens、64物理worker的Docker回放观察器中，C32/W1的state打包与衰减分别约1.94µs和1.20µs，合计约27.7%的消费时间（进程范围24.2%–28.6%）。此成本包含转换/转置和乘法，不能称为纯I/O时间。

窗口化保持每chunk的state访问次数与计算形状，通过“准备W个chunk后连续消费”的顺序，减少preparation对相邻state更新与下一次读取之间的缓存干扰，改善state和消费scratch的时间局部性。同一C32/W8调用中，窗口首块消费约12.94µs，后续块约9.81µs；预读state可消除W1/W8的state打包差距，但完整消费差距仍存在。数据支持state缓存驻留是消费效率的因素，尚不能将全部窗口收益归为state I/O或声称DRAM流量已减少。

C/W联合决定取舍：C增大按L/C减少固定state扫描次数，也增加prepare/solve/readout的二次工作；每窗口prepared footprint为W(6CD+6C²+4D)，使大C下大W更易产生缓存竞争。本轮W1→W8的core夹测GM在C16/C32/C64/C128约为1.114/1.088/1.015/0.991×，呈现窗口收益随C增大而下降的诊断趋势。各格A/A未通过5%门槛，不能将这些比值作为认证的serving收益或精确最优点。

当前实现采用同worker顺序phase batching，尚未重叠prepare与consume执行。未来真正异步流水线的吞吐模型应考虑两阶段取max、启动排空、同步及共享缓存竞争，不能直接沿用顺序窗口的收益结论。

数据与完整边界：REPORT_CN.md、summary.json、joint_latency.csv、consume_phases.csv、run_seed*.json。
