# 核数预算与实际AMX参与核数核查

[完整报告](evidence/REPORT_CN.md) · [原始计数](evidence/worker_counts.csv) · [JIT核查](evidence/isa/summary.json)。

固定原核数扫描的B1/16K、C32/pv2/privateW8，直接复用已冻结native库的每线程profile入口。三次独立进程，四档核数；ordinary CPU occupancy与profile调用计数分别记录，不将CPU忙核数当作AMX饱和度。三个BRGEMM形状的JIT反汇编用于核实AMX ISA。operand helper使用冻结graph的卷积/gate函数，验证与完整graph输出及state逐位一致。

所有程序、构建、统计、ISA反汇编在AMX Docker。服务器项目内先在Docker执行build.py，然后bash run_host.sh，完成后在Docker执行analyze.py。代码与结果独立保存，原核数扫描的native库、源码和性能结果不变。大tensor、compiled libraries、JIT bin留服务器，交付包记录SHA和文本反汇编。

本轮只验证selected KDA recurrence；完整layer/model各算子的AMX利用率没有直接测量。perf_event_open在当前容器返回EPERM，报告保留该限制。
