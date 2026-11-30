# A3B 8K prefill：KDA recurrent core 内部耗时

## 测量边界

采用训练后 A3B layer 0 的真实 4096-token 数值 trace，连续执行两次 4K core，第二次沿用第一次的 FP32 state；q/k/v/g/β 的数值在两次调用中相同。形状为 B=1、H=32、D=128；V6 baseline 使用 C64 和预先生成的 chunk gate prefix，AMX graph 使用 C32、mode 7、tune 447。64 个绑定 core，Docker `amx-a3b-bench`；每次 AMX 调用实际有 32 个 head worker，每个处理 128 个 chunk，共 4096 个 head-chunk。

3 个独立进程、每进程 7 个随机顺序配对窗口。表中的时间是每个窗口两次 4K 调用之和，再取 21 个窗口的中位数；占比是各窗口阶段时间除以该窗口 operator envelope，再取中位数。V6 阶段是顺序执行的全局 wall time；AMX 阶段取**最晚完成 worker**的关键路径，不能跨 worker 相加。独立取中位数使分项与合计有小幅不闭合。

`KC_PROFILE` 二进制对应的源码除命名空间外与普通版逐字一致。profile 与普通二进制的两次输出及最终 state，在 V6 和 AMX 两条路径中均逐位一致；所有计时窗口的 activation pool miss 为 0。插桩改变运行时间，以下数据仅用于内部归因，不能直接计算正式加速比。此前真实 serving 的选定 layer 1，8K prefill recurrent core 为 V6 28.68 ms、AMX 14.19 ms，但 kernel A/A 最大偏差 15.29%，未通过 5% 门槛。

## AMX graph：13 个阶段

| 阶段 | 两次 4K 耗时 | core envelope 占比 |
|---|---:|---:|
| scratch 构造 | 0.032 ms | 0.24% |
| scratch 清零 | 0.019 ms | 0.15% |
| Q/K 归一化与 gate exp | 3.374 ms | 24.93% |
| incoming operand 生成 | 0.288 ms | 2.15% |
| FP32 state → BF16/VNNI pack | 0.877 ms | 6.66% |
| incoming state AMX GEMM | 1.489 ms | 11.26% |
| chunk 内系数构造 | 2.298 ms | 16.85% |
| 下三角 delta 求解 | 1.013 ms | 7.51% |
| readout correction GEMM，含该调用内部 pack | 0.654 ms | 4.90% |
| BF16 输出写入 | 0.415 ms | 3.07% |
| outgoing BF16/VNNI pack | 0.432 ms | 3.22% |
| FP32 state decay | 0.405 ms | 3.05% |
| outgoing state AMX GEMM | 1.250 ms | 9.29% |
| **阶段合计** | **12.555 ms** | **约 93%** |
| **operator envelope** | **13.322 ms** | **100%** |

关键路径 worker 的 wall 中位数为 12.612 ms、thread CPU 为 12.499 ms，start delay 为 0.163 ms；worker 内未归属时间仅 0.054 ms。operator envelope 中，关键 worker 结束后或其开始前未覆盖的部分约 0.75 ms，其中单独记录的 worker 外时间为 0.587 ms。它可能包含输出张量获取、线程调度、operator 入口/退出；现有插桩不能进一步归因。关键 worker 的 42 次调用都没有自愿或非自愿线程切换。

**实现检查：**scratch 构造和清零合计约 0.05 ms（约 0.4%），没有重现之前临时变量申请/释放拖垮 core 的问题。显式的 state pack、两次 state AMX GEMM 和 FP32 decay 合计约 4.45 ms（约 33%），与每个 chunk 读写 FP32 state、在 BF16 tile 上做接口计算的设计相符。系数构造和三角求解合计约 3.31 ms（约 24%），对应 C32 的 chunk 内 O(C²D) 工作。Q/K 归一化和 gate exp 已成为最大的单项（约 25%）；它主要是向量操作，没有 AMX 矩阵计算可直接覆盖。readout correction 的 0.654 ms 包含 `mm()` 中的 BF16 pack，因此不能全算成 AMX 乘法本身。

两次调用的 envelope 分别为 6.578 ms、6.639 ms。各主要阶段在第二次 state 非零时没有系统性增长，符合每个 chunk 使用固定形状算子、而不随已有上下文长度增加工作的预期。

## GPU-flow V6 baseline：8 个阶段

| 阶段 | 两次 4K 耗时 | core envelope 占比 |
|---|---:|---:|
| Q 归一化 | 0.649 ms | 2.14% |
| K 归一化 | 0.623 ms | 2.03% |
| gate prefix | 约 0 ms | 0% |
| intra diagonal | 5.232 ms | 17.13% |
| inter coefficients + inverse | 4.881 ms | 16.09% |
| recompute | 4.966 ms | 16.31% |
| state update | 6.430 ms | 21.18% |
| readout | 7.086 ms | 23.34% |
| **阶段合计** | **29.916 ms** | **约 98%** |
| **operator envelope** | **30.364 ms** | **100%** |

V6 的 gate prefix 为约 0，是因为统一 operator 在 core 入口前已经生成并传入 prefix；它属于完整 KDA operator，不属于此处的 V6 core 计时。AMX 的 gate exp 位于 core 内。两边阶段不能逐行相减归因为纯算法收益。V6 时间主要分布在 diagonal、inter、recompute、state update 和 readout，符合 GPU-flow 多阶段张量图的预期。

## 并行度与剩余疑点

AMX 按 head 保持 state 并串行推进 128 个 chunk，因此 H=32 时只有 32 个活跃 worker，尽管线程池配置为 64 core。所有 worker 的 thread CPU 时间合计与 operator envelope 之比，中位数约为 24.4 个 core 等效占用；这提示一定的 worker 尾部不均衡，但不能只凭此判断成因。

原始输入下，42 次调用里有 39 次最慢 worker 为 task 23 / CPU 95。仅轮换 head 数据 8 位的诊断中，14 次里有 12 次最慢变为 task 6 / CPU 10；仅轮换 CPU 绑定 8 位时最慢位置分散，CPU 95 仍出现 4 次。两个轮换诊断均只有 1 个独立进程，且 host 耗时有波动；因此**不能证明特定 head 数据或 CPU 是根因**。下一次优化前，宜保存所有 worker 的分布并在同一负载时段做交错轮换，以区分数据分布、cache/page placement 和硬件频率。

这份数值 trace 是 layer 0 的独立 core 采样，不是完整 serving 的 layer 1；真实 serving 选定层的 14.19 ms 仅作量级核对，不能与这里带插桩的 13.322 ms 直接比较。

原始记录：[3 次主采样](evidence/core_phase_2x4k_20261201_v1)、[head 轮换](evidence/core_phase_headroll8_20261201_v1)、[CPU 轮换](evidence/core_phase_cpuroll8_20261201_v1)。复现脚本：[采样](core_phase_profile_2x4k.py)、[统计](analyze_core_phase.py)。
