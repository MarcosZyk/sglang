# A3B 4K：为什么 GPU-flow baseline 用到 64 核，仍慢于 32 个 head owner

关闭 SGLang chunked prefill 后的 8K–64K 单次 forward 对照见[长输入复测](UNCHUNKED_LONG_CN.md)。

## 核心结论

**核数增加了，但一次 KDA recurrent-core 调用消耗的 CPU 服务时间增加得更多。**在相同的 64 核绑定下，V7 GPU-flow baseline 的 64 个 worker 都参与计算，平均同时忙约 51–53 核；AMX C32 的 CPU 时间约 98.5% 集中在 32 个 head worker，平均同时忙约 28 核。交错采样中，serving 所用的 baseline C64 比 AMX C32 消耗约 **4.60–4.76 倍进程 CPU 时间**；其并行度只高约 1.8–1.9 倍，因而墙钟仍较长。用服务时间除以平均忙核数作量纲核对，约为 baseline 0.68 s / 52 ≈ 13 ms，AMX 0.14 s / 28 ≈ 5 ms。这是对实测量的分解，不是独立的性能模型拟合。

同设 **C64** 后，baseline / AMX 的逐进程中位配对墙钟比仍为 **2.20–2.26 倍**，CPU 时间比为 **4.16–4.23 倍**。AMX 从 C64 调到 C32 仅带来约 **1.12–1.15 倍**墙钟变化。因此主要差异不来自“32 核对 64 核”或仅仅来自 chunk size，而在于计算图及其 CPU 执行方式。两条路径的低层实现也不同；同 C64 的差异不能全部归因给某一个 graph 改动。

## 实验边界与可信度

输入为训练后 A3B layer 0 的真实 4096-token 数值 trace，B=1、H=32、D=128，从同一个零 FP32 state 开始。只测 **prefill recurrent core 一次调用**，不含短卷积、gate/beta 生成、投影、MoE 或全模型 forward。GPU-flow 的 FP32 chunk prefix 在计时前准备，与 V2 serving 的 core 入口一致。使用 serving 路由的 V7 baseline 和 AVX-512 归约版 AMX 二进制；两者以及 pool 的 SHA-256 与当前 V2 serving 记录一致。全部实验在 `amx-a3b-bench` Docker 内，绑定相同的 64 个物理核；测量时暂停 `amx-explore`，结束后恢复。激活池正式窗口无新增 miss。

三次独立进程各运行 12 个随机顺序窗口；每个窗口每个 arm 测两次。表中时间是每进程 24 次调用的中位数，再列出三进程范围。配对比值先在窗口内取两次中位数，再在每进程内取 12 窗口中位数，列出三进程范围。四个 arm 的输出与 baseline C64 的 NRMS 最大 0.00334，最终 state 的 NRMS 最大 0.00366；均为有限值。

| 计算图 / chunk | 墙钟中位数，三进程范围 | 进程 CPU 时间，三进程范围 | 平均忙核数，三进程范围 |
|---|---:|---:|---:|
| GPU-flow C64，serving baseline | 13.04–13.55 ms | 670.8–681.3 ms | 50.6–52.6 |
| GPU-flow C32 | 13.38–13.90 ms | 695.6–706.6 ms | 50.7–52.6 |
| AMX C64 | 5.78–6.13 ms | 158.8–161.9 ms | 27.0–27.6 |
| AMX C32，serving candidate | 4.97–5.25 ms | 138.1–139.9 ms | 27.6–28.1 |

| 配对控制，分子 / 分母 | 墙钟比，三进程中位数范围 | CPU 时间比，三进程中位数范围 |
|---|---:|---:|
| GPU-flow C64 / AMX C64：固定 chunk | 2.197–2.259× | 4.158–4.227× |
| GPU-flow C32 / AMX C32：固定 chunk | 2.549–2.696× | 4.780–4.933× |
| GPU-flow C64 / GPU-flow C32：只改 chunk | 0.930–0.971× | 0.956–0.971× |
| AMX C64 / AMX C32：只改 chunk | 1.118–1.148× | 1.106–1.131× |
| GPU-flow C64 / AMX C32：serving 两 arm | 2.509–2.552× | 4.600–4.757× |

**波动边界：**同 arm 两次 A/A 墙钟差的最大值，在三次进程里达到 GPU-flow C64 的 10.8%–19.0%、GPU-flow C32 的 3.4%–60.8%、AMX C64 的 9.4%–11.0%、AMX C32 的 15.3%–18.0%。它们没有全部通过既定的 5% A/A 门槛，所以上表墙钟比是稳定方向的探索性结果，不能作为论文的正式加速比。CPU 时间比的三进程方向一致，但它包含执行指令、cache stall 等被调度运行的时间，不等于 FLOP 数或实测内存流量。

已有的独立核占用诊断还确认：baseline 每次的 **64/64 个绑定 worker** 均获得超过 0.1 ms CPU 时间，CPU 时间最多的 32 个 worker 仅占约 52%；AMX 的 32 个 head owner 占约 98.5%。baseline 每 worker 的调度片段中位数约 16，AMX 约 3–4；这支持多次全局阶段调度的存在，尚不能量化 barrier 的单独开销。详见[核占用记录](../core_occupancy_20261201/CORE_OCCUPANCY_4K_CN.md)。

## 当前二进制的阶段 profile

为了避免以旧 V6/旧 AMX 数字解释 V7，另用**相同普通二进制**和对应的当前 AMX profile 二进制，做三次独立进程、每进程 7 个交错窗口。普通版与 profile 版的输出和 state 逐位一致，pool miss 无新增。插桩会改变延迟，以下阶段时间仅用于归因。V7 阶段是全局顺序阶段的 wall time；AMX 阶段是关键 head worker 的时间，二者不能逐行相减为某项纯收益。

V7 C64 的单次 4K profile envelope 中位数为 **12.584 ms**：

| V7 阶段 | 中位数 | envelope 占比 |
|---|---:|---:|
| Q/K 两次归一化 | 0.258 + 0.265 ms | 约 4.0% |
| intra diagonal | 2.175 ms | 17.5% |
| inter coefficients + full block inverse | 2.066 ms | 16.4% |
| U/Z/Kend recompute | 2.100 ms | 16.6% |
| state update | 2.724 ms | 21.7% |
| 独立 readout | 2.709 ms | 21.7% |

AMX C64 的 profile envelope 中位数为 **5.897 ms**。关键 worker 中，Q/K 归一化与 gate exp 为 0.642 ms，chunk 系数构造为 1.870 ms、三角求解 0.411 ms，incoming/outgoing state AMX GEMM 为 0.723/0.500 ms，readout correction GEMM 为 0.415 ms。AMX C32 的 envelope 为 **4.926 ms**，系数构造下降至 0.843 ms，但每 chunk 固定的 state pack/GEMM 随 chunk 数翻倍，抵消部分收益。这解释 C32 有帮助，却不是主要的 2× 级别差距。

## 与 AMX CPU 特性相连的机制

| 硬件/执行约束 | GPU-flow CPU port | AMX graph | 当前证据性质 |
|---|---|---|---|
| 每核私有 **2 MiB L2**，跨核共享 LLC | 4K/C64 的 `Work` 保留约 **296 MiB** 全局中间缓冲；其中 qn/kn 64 MiB、U/Z/Kend/Delta 128 MiB、F/inverse 32 MiB、diag 8 MiB、state snapshot 64 MiB。仅 snapshot 就相当于每 head 2 MiB，且 state 阶段写、独立 readout 阶段读。C32 时 snapshot 增至 128 MiB，`Work` 总量约 **344 MiB**。 | C64 每 head 的局部 scratch 约 **328.5 KiB**，C32 约 **170.5 KiB**，另有 64 KiB/head 的 FP32 state；worker 按 head 连续推进 chunk。 | 源码容量模型和 L2 sysfs 容量；**不是实测 DRAM 流量或 cache miss**。说明局部驻留的机会与跨核传递的结构性差异。 |
| AMX BF16 tile 的矩阵输入需要合适布局 | baseline 已使用标准 CPUBlas BF16 pack/BRGEMM，Q/K 也用 AVX-512；但分离的 U/Z/weighted key、state snapshot、Delta、readout 使 producer 与 GEMM 消费者之间重复转换和打包。 | 在 chunk owner 内生成并使用 BF16/VNNI 输入，FP32 state 保持规范布局；局部 incoming/outgoing GEMM 消费后释放 scratch。 | 源码路径与阶段 profile。不能声称 baseline 没用 AMX，也尚未量化每次 pack 的净收益。 |
| CPU 核数有限，head 内存在连续 state 依赖 | GPU 的 token/head、chunk/head、BV32 state、BV64 readout 网格映射为约 **7 次全局 `parallel_for`**；64 核可参与，但各阶段结束后才进入下一阶段，并把每 head 的数据交给不同任务。 | 一次主要的 head-owner `parallel_for`，H=32 时最多 32 个 owner；同一个 worker 连续处理其 head 的 64/128 个 chunk。 | 源码及核占用。调度片段差异可见；**barrier 的独立耗时尚未隔离**。 |
| 循环依赖的求解方式 | 为暴露 GPU 并行度，构造块内系数和完整 block inverse，再产生全局 U/Z/Kend/Delta 与 state snapshot。 | 先读入当前 state，再对本 chunk 的 state-dependent residual 直接作下三角求解并就地 readout/update。 | 源码数据流与同 C64 控制；同 C64 仍包含低层实现差异，不能把全部 2.2× 算作“去逆矩阵”收益。 |

这台机器的共享 LLC 标称约 504 MiB；仅凭 296 MiB 的缓冲容量不能推断 LLC 溢出或 DRAM 瓶颈。这里的 baseline 是经过 CPU 必要适配的 **GPU-dataflow port**，已有标准 AMX BF16 GEMM、AVX-512 归一化、workspace 复用和 activation pool。慢并非没有使用 AMX，也不是每次申请 296 MiB。更准确的 motivation 是：**为了 GPU 内部并行而拆开的全局阶段，移到这台 AMX CPU 后把同一 head 的依赖链变成大规模跨阶段中间结果和多次调度；减少每次调用的资源消耗，比把该链拆给更多 CPU 核更重要。**

## 论文表述边界与后续因果实验

目前可以主张“64 核确实参与，但 CPU 服务时间约为 32-head-owner 实现的 4.6–4.8 倍；同 C64 控制仍显示约 2.2× 探索性墙钟差距；chunk 调优只能解释小部分”。**不能**声称 296 MiB 都访问了 DRAM、L2 miss 降了多少、barrier 占了多少，或“全部收益纯粹来自 graph”。正式论文若要把缓存、pack、inverse/solve、同步分别写成独立 design contribution，需要在同一 C64 上做单因素 ablation，并采 PMU cache/带宽/指令计数；同时取得通过 5% A/A 门槛的复测。完整 layer 与 e2e 收益应继续按既定七指标另行报告。

复现：[4-arm 交错采样](ablate_chunk_4k.py)、[其汇总](analyze_chunk_4k.py)、[当前阶段 profile](profile_graph_4k.py)、[其汇总](analyze_graph_phase_4k.py)、[Docker host wrapper](run_graph_phase_4k.sh)。[原始及汇总 JSON](evidence/)保留输入、二进制、脚本哈希与正确性记录。
