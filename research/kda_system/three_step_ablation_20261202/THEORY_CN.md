# 三步优化的依赖与成本模型

第一步改变的是块内计算的展开方式及中间量的生命周期。GPU 原路径的 state 递推也沿时间 chunk 顺序执行；GPU 为并行准备所有 chunk，提前物化与 incoming state 无关的变换，并将递推、readout 分开。AMX 以 head 为并行任务，每个 head 内直接递推，在同一次 chunk 消费里完成输出和 state 更新。

将 gate 加权吸收到 R 和下三角系统 L 中，令 B 为 beta 对角阵、S 为 incoming state，块内 residual 的实数代数形式可以示意为：

\[
\Delta=L^{-1}B(V-RS).
\]

GPU 分阶段图提前构造 \(U=L^{-1}BV\) 与 \(W=L^{-1}BR\)，随后做 \(\Delta=U-WS\)。AMX 先计算 incoming prediction，再直接求解 \(\Delta=\operatorname{solve}(L,B(V-RS))\)。因此可以省去显式完整逆矩阵和 W 的额外变换，以及供独立 readout 使用的全序列 chunk state snapshots。直接三角求解仍需执行，不能说 AMX 删除了全部三角计算。BF16 operands 与运算顺序会导致跨算法数值差异，实数恒等式不保证逐位一致。

该算法重排与微内核、chunk 大小共同决定第一步实测收益。G→S1 的主对照使用 C64→C32，独立回放中的 G→S64 与 S64→S1 保留同一捕获输入，用于检查算法/实现替换的收益是否在固定 C64 下仍存在。这里没有真实 GPU 硬件测试，也没有“只改变算法 FLOPs、保持每条微内核指令相同”的控制。

第二步保持每 chunk 的计算和 state 逻辑访问次数，改变准备/消费的排列：

- W1：P0 → Q0 → P1 → Q1 → …
- W8：P0 … P7 → Q0 … Q7 → P8 … P15 → Q8 … Q15 → …

P 为 preparation，Q 为 consume。连续 Q 保持相邻 state update、下一次 state pack/incoming 间的时间局部性，减少 preparation 对消费 scratch 和 state 的缓存干扰。W 不会让下游 GEMM 自动将多个 chunk 合并为更大的矩阵；direct solve 与 state 依赖仍逐 chunk 前进。它也没有把 state 的逻辑读写次数降为原来的 1/W。CPU private 路径按阶段顺序执行，尚无异步生产/消费重叠。

设 N=ceil(T/C)，P(C) 为每 chunk 准备成本，Q(C,R) 为 value 宽度 R 的消费成本，K 为缓存/调度干扰，F 为调用和并行区固定开销，顺序窗口可以概括为：

\[
T_{\mathrm{owner}}(C,W)\approx N[P(C)+Q(C,128)]
 +K(C,W,128)+F(C,W).
\]

增大 W 的主要机会在于降低 K，代价是 prepared 工作集增大，约为 \(W(6CD+6C^2+4D)\) 字节。C 增大减少 N 和固定 state 扫描次数，却增加三角/系数相关二次工作，并放大 prepared footprint。因此 C/W 应联合调优；不能假定二者独立，也不能按异步流水线的 max(P,Q) 模型预测当前 private 窗口。

第三步固定 C/W，将 value 128 切成两个独立的 R64 state 分区。每个 rank 仍为整个 head 准备同一份 P，随后只消费自己的 Q(C,64)。在本轮 B1/H32/64-worker 几何中，活跃 worker 从32增到64，但准备 CPU 总工作重复为两份。忽略负载不均的近似关键路径为：

\[
T_{\mathrm{value2}}(C,W)\approx
 N[P(C)+Q(C,64)]+K(C,W,64)+F_{\mathrm{value2}}.
\]

即使假设 Q(C,64)=Q(C,128)/2，也只有消费部分被二等分，准备与固定开销保留。实际 Q 的变化还受到较窄 GEMM、AVX512 solve、每核 state/scratch 工作集和机器并发负载影响；本轮没有频率/PMU 因果测量，不把这些可能因素说成已单独证实的原因。shared preparation 是另一个变量，会改变准备复制和同步，不并入第三步 value-only 的收益。

完整实测、数值检查、A/A 与计时边界见 [evidence/REPORT_CN.md](evidence/REPORT_CN.md)。
