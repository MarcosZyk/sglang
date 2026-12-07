# A3B 长序列激活缓冲复用修复（2026-11-29）

## 结论

已在 SGLang A3B CPU serving baseline 中实现**模型构造时预留、逐层复用**的大张量缓冲池。PyTorch CPU allocator 在进程初始化时注册；模型加载阶段保持直通，A3B 模型构造末尾按实测容量预留并触页 **1,002,086,784 bytes（955.66 MiB）**，只在 model forward 期间启用复用。小于 1 MiB 的申请保持原分配路径，缓存上限为 2 GiB。GPU-flow KDA operator、MoE GEMM 和模型权重未改变。

这属于 **CPU baseline 必要的工程修复**，不作为 KDA/AMX 算法 redesign contribution。原 2K/4K 异常的主要原因确实是中间张量反复申请后的缺页和释放成本；修复后投影、短卷积和 recurrence 的时钟基本按 token 数增长，recurrence 在 KDA layer 的占比由 1K 的 **19.6%** 增至 2K 的 **21.6%**、4K 的 **27.1%**。此前“1K 占比达峰后下降”的现象不能解释为 KDA core 的固有长度规律。

## 实现与安全边界

- [cpu_pool.cpp](cpu_pool.cpp)：线程安全的有界 best-fit 大块缓存，持有块时复用原地址；额外记录命中、未命中、容量和高水位。池在 `sitecustomize` 阶段注册，避免在 forward 中替换 PyTorch allocator。
- [pool_plugin/profile_runtime.py](pool_plugin/profile_runtime.py)：A3B 模型构造时执行 [plan.json](plan.json) 的固定预留并触页；forward 入口启用、出口关闭池，逐层执行时返回的中间缓冲供后续层复用。该 plan 从探索性 1K/2K/4K trace 的同时存活峰值生成，包含 22 个容量类，明确绑定当前 A3B 配置和 `max_prefill_tokens=4096`。
- 模型加载时 allocator 仍直通；并发分配有互斥保护，隔离测试中 4 个同时存活张量的地址不重叠；超过测试池预算的 160 MiB 块在释放时未进入缓存，超额 `reserve` 被拒绝。当前性能验证范围是 batch 1、单请求、最长 4096 prefill tokens；并发请求下的缓存容量与延迟仍需另测。

## 七指标：默认 allocator 与预留复用

单位 ms，数值为每组独立取中位数；加速比是描述性跨进程比较。默认 allocator 来自 1 次干净模型加载、每长度 4 条正式样本；预留复用来自 2 次独立模型加载、每长度 8 条正式样本。每次请求只输出 1 token，因此没有后续 decode forward。

| 指标 | 1K 默认 → 复用 | 2K 默认 → 复用 | 4K 默认 → 复用 |
| --- | ---: | ---: | ---: |
| prefill-kernel（recurrence） | 3.78 → 3.75 | 6.33 → 6.54 | 15.54 → 14.22 |
| prefill-KDA-layer | 19.75 → 19.15 | 47.96 → 30.28（1.58×） | 129.44 → 52.39（2.47×） |
| e2e-prefill（TTFT） | 483.69 → 468.53 | 1339.21 → 746.12（1.79×） | 2952.21 → 1287.08（2.29×） |
| decode-kernel | N/A | N/A | N/A |
| decode-KDA-layer | N/A | N/A | N/A |
| e2e-decode | N/A | N/A | N/A |
| e2e-total | 483.79 → 468.61 | 1339.31 → 746.19（1.79×） | 2952.31 → 1287.17（2.29×） |

2K/4K layer 时钟与先前仅用于诊断的内存保留进程 **30.84 / 52.16 ms** 接近，验证了有界缓冲复用能够修复相同瓶颈，而无需设置进程级 `MALLOC_MMAP_THRESHOLD_`、`MALLOC_TRIM_THRESHOLD_`。recurrence core 本身没有显著提速，不应把 layer/e2e 的收益归给 core redesign。

## 修复后的层内缩放

目标 A3B decoder layer 1，64 核、BF16、当前 GPU-flow CPU KDA baseline，所有数字是正式样本的中位 ms。不同阶段各自取中位数，不要求精确相加。

| 阶段 | 1K | 2K | 4K |
| --- | ---: | ---: | ---: |
| 输入投影 | 2.05 | 3.58 | 7.19 |
| 短卷积 | 0.87 | 1.51 | 2.67 |
| gate / beta | 0.33 | 0.51 | 1.14 |
| recurrence core | 3.75 | 6.54 | 14.22 |
| gated RMSNorm | 0.43 | 0.69 | 1.64 |
| KDA operator wall | 5.50 | 9.25 | 19.68 |
| 输出投影 | 0.92 | 1.75 | 2.33 |
| MoE | 10.14 | 14.92 | 22.51 |
| 完整 KDA layer | 19.15 | 30.28 | 52.39 |

五个长度的层内耗时比例与局部例外分析见 [LENGTH_PROPORTIONS.md](LENGTH_PROPORTIONS.md)。

## 中间长度覆盖性验证

同一预分配表未针对 1536/3072 tokens 单独设置容量；补充的 1 次模型加载、每长度 4 条正式样本也全部 **0 pool miss、0 目标层 minor fault**，输出 ID 分别为 **8974 / 5365**，与默认 baseline 一致。1536 的 KDA layer **64.48→24.38 ms**、e2e-total **1480.87→616.71 ms**；3072 分别为 **93.78→42.33 ms**、**2585.03→1002.34 ms**。这组用于检查尺寸泛化，不与上面的两次加载主结果合并。原始记录见 [中间长度 trace](evidence/pool_sweep_20261129T112501Z/status.json)。

## 正确性、内存与首次执行

两次模型加载的输出 token ID 分别为 1K **11**、2K **59800**、4K **13**，逐一与默认 allocator 和先前内存保留对照一致。目标层每次仍只有一次 EXTEND、一次 KDA operator、一次 MoE CPU 调用；MoE 工作区地址在单次模型加载内保持稳定。2K 的 8 条正式样本中仅 2 条各有 **1 次**进程级 minor fault，其余目标层样本为 0；4K 的 8 条均为 0。全部正式样本池未命中数为 0。两次加载的 4K KDA layer 中位数分别为 **52.36 / 52.77 ms**。复用版本 e2e A/A 配对相对差中位数为 1K **1.41%**、2K **1.93%**、4K **1.65%**。进程采样 RSS 约 **96.7 GiB**，正式样本间保持稳定。

首次 warmup 的整个 model forward 仍有一次性 minor faults（两次加载的 1K 约 59k、2K 约 40k、4K 约 65k），但同期缓冲池未命中数均为 0。这些首次执行成本还包括池外内存与算子初始化，不能归因于本次已修复的反复大张量申请。正式样本前按原实验流程执行两轮 warmup；未把首次 warmup 的时钟当作稳态 benchmark。

短句和约 6.6K-token 长文本的端到端生成、6843-token 跨分块 prefill 与 64-token decode 的正确性对照见 [E2E_CORRECTNESS_REPORT.md](E2E_CORRECTNESS_REPORT.md)。

## 复现与证据

Docker image digest `sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`；模型 revision `e1df551a447157d4658b573f9a695d57658590e9`。精确源码和二进制 SHA、启动参数、输出检查、每条原始时钟见 [汇总](results/summary.json)、[两次独立加载 trace](evidence/pool_sweep_20261129T111923Z/status.json)、[探索性无预留 trace](evidence/pool_sweep_20261129T111544Z/status.json)。主实验使用的 runner 原始版本已按 SHA 保存于 [实验快照](evidence/pool_sweep_20261129T111923Z/run_pool_sweep.py)；当前 runner 额外支持用 `AMX_LENGTHS` 指定覆盖性测试长度。隔离构建与测试：[build_pool.py](build_pool.py)、[test_pool.py](test_pool.py)。
