# G→N→A 直接收益补测

固定P64/B1/L4096/H32/D128，复用上一轮真实首个 KDA 层捕获（SHA256 e9a54063e86eae08e5ac2650ca08d59c5776f5ffb16c5414ab314fcf1111e8ec）。不重加载模型、不重跑内部三模块或其它长度/核数。

G 复用当前 canonical GPU-flow V7 的 prefill 数学和 large-grid/safe-gate 决策，只增加 caller-owned output 的 C++ body 计时入口；GPU 的完整 inverse、U/Z recompute、state snapshots与独立 output 均保留。N=C64/W1/flags0，A=C32/W8/flags3，沿用已验证实现。

prefix 是上游 gate_stage 的 chunk64 FP32顺序累加结果，按现有 prefill recurrence 指标放在主计时外。三者时钟均覆盖验证、共同输出清零、完整recurrence及正常派发/结束同步，排除 Python/C10、conv/gate/norm、state reset和prefix。G 保留当前通用库的阶段scratch构造，不补 dummy 工作。G→N解释算法/表示/dataflow完整包，不拆成inverse单项收益。

先在计时外验证 G run_out 与 canonical core_prefill_prefix 输出/state逐位一致，N/A相对G均finite且NRMS≤0.02（采样前声明）。每次主调用重置相同state、计时后核对输出/state和persistent workspace/initialized bytes无增长。

首轮 warm 回放中，A 在 N→A/G→A 两个对照的中位延迟为4.682/5.252 ms，相差约12.2%。据此统一每次主调用前的输入准备。逐次重建conv/gate tensor的诊断轮引入大块分配并增加波动，因此最终只使用持久buffer：一次计算captured QKV/activated gate/beta和chunk64 prefix，之后每臂仅将相同数据写回固定buffer，再重置相同state；这些步骤均在C++ kernel时钟之外。该对照针对实际出现的入口状态差异，不是默认冷缓存协议。N/A也统一准备但不消费prefix，G→N仍不计被省去的上游prefix时间。

修正后只再跑三条直接边 G→N、N→A、G→A，各3 A/C/A、每臂一次，27个主样本全量保存。由同一回放进程执行，64个worker逐核绑定到后两物理组各32核，预留全部SMT兄弟；N/A实际32head owner，各组16个。G仍保留原staged任务划分，不将N的绑定审计误报为G活跃任务数。

600秒预算。三条边与隔离恢复验收完成即停止，无自动扩测或删点门禁。G→N、N→A和总收益都取直接配对，不相乘，不与上一轮绝对latency拼接。
