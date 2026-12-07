# Recurrent core 临时内存审计（2026-11-30）

## 七项指标

| 指标 | 本次结果 |
|---|---|
| prefill-kernel | 仅此项有新测量。A3B 第一 KDA 层捕获输入，B1/H32/D128、64 个平衡 CPU 核；T=6843、C64 且双方都复用输出页时，GPU-flow CPU port / AMX owner core 为 **1.79–1.85×**（两个通过 A/A 的独立进程）。这是独立 core 调用，不是 serving 时延。 |
| prefill-KDA-layer | N/A |
| e2e-prefill | N/A |
| decode-kernel | N/A |
| decode-KDA-layer | N/A |
| e2e-decode | N/A |
| e2e-total | N/A |

## 判定

1. **大块 baseline 工作区并未在每层反复 malloc/free。** GPU-flow CPU port 的 `Work` 是 `thread_local`，`reuse=True` 时同形状直接复用；本次测量每个形状先 warmup 三次。形状、调用线程或 C 改变时可能扩容，但不能将 107 MiB U/Z 和 107 MiB 快照容量描述为每次调用重新申请的成本。每次仍会新建 chunk 元数据、阶段回调的小 `std::vector`/GEMM scratch，并创建输出张量。
2. **AMX 候选也不是零分配。** `reference`/mode7 在每个并行回调中构造 `Scratch`；当前长 prefill 的 C32 约 170.5 KiB/worker，C64 约 328.5 KiB/worker。两版都创建新的逻辑输出，默认均为 `at::zeros`。现有 A3B serving 的 CPU activation pool 会在已配置的 model forward 内复用这些输出背后的页；本次 T=6843 试验单独预留了输出块，超过 serving 池原先的 4096-token 单次 prefill 规划。
3. **此前主要 core 收益不能归因于临时变量的申请释放。** 仅缓存 baseline 阶段小 scratch 而不改算法，T=326/1286/6843 的 accepted 进程比值（原版/缓存版）为 0.985–1.011×；输出和状态逐位一致。长序列给双方都预留输出页后，仍有 1.79–1.85× 的 C64 差距。仅复用 AMX 版 worker scratch、保留每次清零和全部计算，在当前 serving 选用的 C32 上也没有稳定收益。此前 matched profile 在 T=1286 的 correction construction 为 2.498→0.405 ms，remaining runtime 则为 0.203→0.326 ms；它支持“计算/数据流改变”这一解释，但阶段组本身并不能单独测出每种机制的贡献。

## 隔离对照与原始证据

| 对照 | T | 通过 A/A 的进程 | 结果 |
|---|---:|---:|---|
| GPU-flow port 原版 vs 仅缓存小 scratch | 326 | 3/3 | 原版/缓存版 0.989–1.011× |
| 同上 | 1286 | 3/3 | 0.991–1.011× |
| 同上 | 6843 | 2/3 | 0.985–0.989×；rep2 的 A/A 偏差 5.80%，排除 |
| 默认输出 vs 预留输出池，双方相同策略 | 6843 | 2/3 | 默认：port 29.20、29.54 ms，AMX 19.31、20.02 ms；池化：port 20.80、21.30 ms，AMX 11.59、11.51 ms。rep1 池化 A/A 偏差 6.17%，排除 |
| AMX 原版 vs 仅复用 worker scratch（C32） | 326/1286/6843 | 各 3/3 | 与原版逐位一致；每次清零后没有稳定加速。T=6843 原版 8.95–9.05 ms，复用版 9.14–9.36 ms |
| AMX 原版 vs 仅复用 worker scratch（C64） | 326/1286/6843 | 2/3、3/3、3/3 | 与原版逐位一致；没有测到加速。T=326 rep1 A/A 偏差 6.60%，排除 |

每个独立进程执行 20 个随机顺序窗口，每个 arm 同形状 warmup 三次；A/A 门槛 5%。输入来自同一个真实 A3B 第一 KDA 层捕获，状态在计时前复位。worker-scratch 对照保留原构造时的向量清零语义，只改变对象及底层存储的生命周期。小 scratch 对照与 GPU-flow port 逐位一致；AMX 候选相对 port 的输出 NRMS 为 0.330–0.352%，状态 NRMS 为 0.250–0.330%。这些数值是当前隔离算子的检查，不是端到端文本正确性测试。

T=6843 的 BF16 输出为 56,057,856 bytes（53.46 MiB）。默认双方每次各有约 13,687 次 minor fault；池化双方每次均为 0，且每次恰有一次输出块命中、零 miss。池化路径仍执行 `at::zeros` 的输出清零，因此默认/池化的差额包含新页首次触碰和分配器行为，**不可直接写作 malloc/free 时间**。池在该试验只拦截这一种大输出申请；小 `std::vector` 未受它影响。

## 对设计贡献的归类

- **baseline 必要工程**：稳定的输出页/工作区复用、阶段小 scratch 的合理预留、移植所需的 CPU BF16/FP32 接口适配。这些可以保障公平比较和 serving 稳定性，不应单列为 AMX KDA 学术贡献。当前 AMX worker scratch 仍每次构造，若后续要预分配，应作为工程清理并与两版共同控制。
- **有硬件依据的数据流/算法设计**：按 request/head 持有 64 KiB 状态，在状态旁直接解真实 correction RHS，取消完整逆矩阵和全局 U/Z、跨阶段快照的物化；共享 incoming GEMM，直接生成 AMX BF16 operands，并按 L1/L2、寄存器与任务并行度选 C/worker scope。这改变了所算对象、生产消费顺序和存储流量，不能等同于把同一临时数组从 malloc 改为缓存。旧报告给出的 U/Z 与 snapshot 107 MiB 是**每个调用实际写读的逻辑数据规模/缓冲容量**，即使地址复用，其数据流仍存在；它不是每次申请次数或 PMU DRAM 字节数。
- **边界项**：此前独立 outgoing 路径的 “outgoing-specific workspace / scratch reduction” 主要删去未使用数组及清零，适合保留为实现清理或消融控制，不应并入主设计收益。旧论文 `background_motivation.source.tex` 的 “port allocates 107 MiB ...” 容易让读者理解成每次 malloc；建议下一版改成 “maintains reusable 107 MiB transformed tables and 107 MiB snapshots, and rewrites/reads them on each call”。此前 2× 级总收益也不能仅凭这次隔离试验精确拆给各设计点；需沿用其现有机制消融与 matched phase profile。

## 复现边界

源码与脚本在本目录：`bench.py`/`run.sh`（baseline 小 scratch）、`bench_output_pool.py`/`run_pool.sh`（共同输出页）、`bench_worker_reuse.py`/`run_worker_reuse.sh`/`run_worker_reuse_c32.sh`（AMX worker scratch）。`evidence/` 保存全部原始 JSON、构建哈希和被排除样本。本次 Docker image ID 为 `sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`；port binary `d6c42a5c...`，AMX binary `e2e8ee20...`，worker control binary `101166e4...`。实验使用共享 pipeline flock，并在退出后恢复了 `amx-explore`。这些是 standalone prefill core 数据；不推断 layer 或 e2e 加速。
