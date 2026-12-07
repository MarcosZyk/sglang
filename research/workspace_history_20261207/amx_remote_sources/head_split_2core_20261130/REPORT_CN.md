# A3B KDA：单个 head 拆给两个 AMX CPU core 的首轮探索

新增同代码 128-value 单 owner 与 64-value 双 owner 的 [A3B 4K latency breakdown](LATENCY_BREAKDOWN_4K_CN.md)：双 owner 的共享准备约占新增 CPU 服务量的 76%，64-value 路径的 AMX/pack/solve 缩减也不理想；该阶段采样因 A/A 噪声仅供设计归因。

## 结论

对单请求、32 heads、64 个绑定物理核的 A3B 4K prefill recurrence core，按 128 维 value 轴拆成两个 64-row owner 是可行的。两个 owner 分别持有同一 head 的 FP32 state 上下半部，独立按时间顺序推进所有 C32 chunks；它们写入不重叠的输出与 state，**不需要跨 core reduce**。最好的流式原型把 core 从约 4.81–4.91 ms 降至 3.82–3.85 ms，三进程配对加速比几何均值 **1.263×**（范围 1.258–1.266×）。

该方案消耗约 **1.51–1.54× 进程 CPU 时间**，因为每半个 head 都重复 Q/K 归一化、gate 和系数构造。32 核单请求、或 64 核且 batch=2 时，拆分分别退化到 **0.733× / 0.754×**。因此只应作为 **head 任务不足时的条件路径** 继续验证，不能全局启用。

这是提取自训练后 A3B layer0 的 core-only 实验，不是实际 SGLang layer1 forward 或 serving 对照。固定七指标在本轮均为 N/A：prefill-kernel、prefill-KDA-layer、e2e-prefill、decode-kernel、decode-KDA-layer、e2e-decode、e2e-total。这里展示的 4K core-only 时钟是预备诊断，不能填进正式七指标表。

## 依赖与实现

每个 head 的 Q/K/逐通道 gate 决定共享的块内因果系数 F/L；给定它们后，incoming state 预测、delta 的前代求解、readout 和 outgoing state 更新都可以按 value 维分成独立行组。同一行组内的 chunks 仍严格按时间顺序执行。

比较三种组织：

1. 当前单核/head：kda_cache_vecnorm.reference，C32、mode7、tune447，每个 head 一个 owner。
2. 共享准备的两阶段版本：并行生成每个 chunk/head 的 Q/K、F/L、加权 key；随后以每 head 两个 64-row job 消费。窗口 W8/32/128 控制共享缓冲容量与 barrier 数。
3. 流式双 owner：每半个 head 独立构造 Q/K 与 F/L，不写全局 prepared 表，也不在每个 chunk 设跨核 barrier。第一版沿用普通系数/求解循环；对齐版改用当前 AMX core 的寄存器驻留系数与三角求解。tuned_128 是同一新代码的单 owner 控制，tuned_64 才是两个 owner。

原型代码：[split_head_tuned.inc](split_head_tuned.inc)、[build_tuned.py](build_tuned.py)、[explore_tuned.py](explore_tuned.py)。构建前须在同一 Docker 中先运行既有 avx_norm_v1_20261201/build_vecnorm.py；构建脚本以其冻结的生成源码为基底，追加本试验算子。两阶段及初版流式对照保留在同目录。原始进程 JSON 和 [analysis.json](evidence/analysis.json) 位于 evidence 目录。

## 测量与正确性

- 输入：真实训练后 A3B KDA layer0 的 4096-token Q/K/V/g/β trace，B1/H32/D128；B2 对照是同一 trace 的两个独立序列与 state slot，属几何控制而非真实 batch 请求。
- 在 amx-a3b-bench Docker 内运行，64 或 32 个均衡绑定物理核。输出 activation pool 在计时前预留，对齐版正式窗口的 minor page fault 均为 0。amx-explore 在同一 pipeline lock 保护的计时期间暂停，脚本退出时恢复。
- 每组 3 个新进程，每进程 12 个随机顺序窗口，每窗口含两个相同 baseline 和候选。进程内先算每窗口两个 baseline 平均值除以 candidate，取中位数；三进程再取几何均值。
- B1/P64、B1/P32、B2/P64 的零状态及非零续接状态均与当前 core 的输出、最终 FP32 state **逐位一致**（最大 NRMS 为 0）。tuned_128 与当前 core 的时间近似相同，减少了换实现本身对双核结论的干扰。

| 核数 / 输入几何 | 当前单核/head，中位数三进程范围 | 双核/head，中位数三进程范围 | 配对加速比，GM（进程范围） | 候选 / 基线 CPU 时间 |
|---|---:|---:|---:|---:|
| 64 核，B1/H32，4K | 4.805–4.913 ms | 3.821–3.855 ms | **1.263×**（1.258–1.266×） | 1.509–1.536× |
| 32 核，B1/H32，4K | 4.732–4.834 ms | 6.478–6.542 ms | 0.733×（0.725–0.740×） | 1.403–1.412× |
| 64 核，B2/H32，两个 4K | 5.285–5.326 ms | 6.896–7.378 ms | 0.754×（0.741–0.761×） | 1.388–1.403× |

B1/P64 时，基线进程 CPU 时间除以墙钟约为 **28.4–28.6 个忙核**，双核版约为 **52.9–55.4 个忙核**，与 32→64 个 value owner 的目标相符。这个比值不是逐线程 CPU ID 记录，不能证明每对 owner 始终固定在特定两个物理核。

## 失败控制与机制

| B1/P64 探索 arm | 与同期基线的配对 GM | 解释 |
|---|---:|---|
| 共享准备，W32/RV128 | 0.644× | 只拆阶段、不拆 value，缓冲和 barrier 本身很贵 |
| 共享准备，W32/RV64 | 0.825× | 两个 value owner 有收益，但不足以抵消共享表与阶段成本 |
| 简单流式，RV128 | 0.783× | 第一版未对齐当前寄存器优化，不能作为公平单 owner 控制 |
| 简单流式，RV64 | 1.003× | 两核并行抵消低层实现差距，仍无净收益 |
| **对齐版流式，RV128** | **1.008×** | 与当前 core 基本持平的单 owner 控制 |
| **对齐版流式，RV64** | **1.263×** | 保留当前系数/求解优化后得到净收益 |

W128 的共享版本每次约有 24,578 次 minor fault，不能作为缓存收益判断。W32/RV64 与基线无正式窗口 minor fault，其回退不能只归因于缺页。B1/P64 对齐版两核的 CPU 服务量约增加一半，但在空闲核心上并行后墙钟下降约 21%；当 head 任务已占满核心时，额外服务量形成第二波任务，墙钟反而增加。

## 为什么没有接近 2×

一次调用的墙钟近似等于进程 CPU 时间除以等效忙核数。B1/P64 的当前 core 消耗约 137.5–139.1 ms 进程 CPU 时间、等效忙 28.4–28.6 核；双 owner 消耗约 207.4–213.1 ms、等效忙 52.9–55.4 核。并行度只提高约 1.85–1.95 倍，总 CPU 工作量却提高 1.51–1.54 倍，所以墙钟收益约为两者之比，实测配对几何均值 1.263×。这不是因为 SGLang 把一个请求切成两次 prefill；本实验是一个 B1/4K 的完整 core forward。

额外工作来自每个 value owner 重复执行完整 Q/K 归一化、gate exp、inclusive operand、F/L 因果系数和 weighted-key 生产；只有 state 读取、按 value 的三角修正、readout 与 state 更新被分半。64-value 的 AMX GEMM 尺寸和调用数也不同。上述 1.51–1.54 倍是完整 CPU 服务时间，**不能据此把多出来的每一毫秒都归给重复 Q/K**；还需阶段级控制来分开重复算术、pack/GEMM 效率和任务调度。

若保持当前 1.52 倍总工作量，要达到 1.6× 墙钟加速，需要等效忙核数相对基线增加约 2.43 倍，即从约 28.5 核增至约 69 核，超过本次 64 核预算。即使双 owner 能持续忙满 64 核，按当前 CPU 服务时间估算也只有约 1.45–1.51×。要接近 1.6×，必须同时减少重复准备或 AMX 小面板的额外开销。现有共享准备 W32/RV64 只有 0.825×，说明简单全局物化与阶段 barrier 不是直接的修复。

## 可信度与下一步

全部三组的 baseline A/A 最大单窗口偏差分别为 B1/P64 **26.9%**、B1/P32 **15.4%**、B2/P64 **23.0%**，未通过项目既定 5% 门槛。B1/P64 的三进程中位配对比值很接近，方向清晰，但 **1.263× 仍是探索性数字，不能作为论文正式收益**。主机共享资源和单次尖峰尚未被逐线程解释。

下一步是把 C32/RV64 双 owner 加入统一 C++ KDA operator 的可选路径，并在启动时已知的 core budget 与实际 B×H 下选择。初步规则应限制在 2×B×H ≤ P 且足够长的 prefill；边界要由 serving 数据确认。随后在真实 A3B layer1 的 4K forward 与 8K 请求（两次 4K）中复核七指标、长文本正确性、CPU 时间与 A/A，再决定是否进入主设计。
