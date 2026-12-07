# 对照 FSA / NSA：当前 AMX KDA 设计是否充分

复核日期：2026-11-05。对照对象为用户给定的两份完整 PDF；当前实现及主实验保持不变。本次为设计评审，不产生新性能结果。

**判断：当前工作有具体且已验证的 kernel 切入点，但目前的机制归因、架构解释和适用边界还不足以支撑一篇定位宽泛的“AMX 上现代 VLM serving 重设计”论文。更可信的路线是以 FSA 为直接参照，把一个 KDA operand-production 问题做深。单 kernel 达到 1.30× 可以满足项目目标；无需额外要求端到端达到 1.30×。这不是会议录用保证。**

## 1. 对标的是两种不同类型的贡献

### FSA：保留算法，重设计执行方式

[FSA: An Alternative Efficient Implementation of Native Sparse Attention Kernel](https://proceedings.iclr.cc/paper_files/paper/2026/file/428ceef2cd8a53add7213e04d1746479-Paper-Conference.pdf)，ICLR 2026，21 页。

- 原 NSA 为每个 query token 批处理一个 GQA 组的 query heads。小 GQA 组不能有效填满 GPU 的矩阵执行形状，造成 padding 与冗余 KV 加载。问题明确到**哪个维度不足、哪些工作被浪费**（§1，PDF pp.1–2；§3.1，p.4）。
- FSA 交换循环顺序：以 KV block 为外层，将访问该 block 的 query tokens 批处理。核心不是增加优化数量，而是**改变谁与谁组成矩阵 tile**（§3.1、Fig.1，pp.4–5）。
- 新顺序引入非连续 query gather、跨 thread block 的结果合并及 softmax 统计。作者实现反向索引/输出映射、独立统计与 reduction kernel、紧凑缓冲及 early return，把中央设计带来的新问题处理完整（§3.2，pp.4–6）。
- 作者对包括辅助 kernel 在内的算量、逻辑访存及临时空间进行分析，并讨论随机访问、attention sink、配置选择和 fallback 的代价（§3.3，p.6；Appendix E，pp.15–18）。
- 评估既有 kernel，也有训练/prefill、attention/MLP 分解、机制消融及数值/任务证据（§4，pp.7–10；Appendix D，pp.14–15）。

FSA 报告对 NSA 的平均 kernel 收益 1.6×，平均端到端训练收益 1.09×，平均 prefill 收益 1.11×（abstract，p.1；§4.2–4.3，p.8）。这支持“系统 kernel 贡献不必有 30% 端到端收益”，但不能把该论文的结果视为跨任务/跨硬件的录用门槛。

FSA 的适用条件也有限：小 GQA 组收益更强，较大 GQA 组部分配置接近 NSA；decoding 的主要收益来自原 NSA 的稀疏性，不能算成 FSA 循环重排的独立贡献（§4.3，pp.8–9；Appendix G，pp.19–20）。

### NSA：算法与硬件共同设计

[Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention](https://arxiv.org/pdf/2502.11089)，此次下载为 arXiv:2502.11089v2，27 Feb 2025，25 页。

- 先区分 prefill/training 与 decode 的算量、访存需求，指出理论稀疏不一定等于实际 latency 改善（§2.1、§3.1，pp.3–6）。
- compression 提供全局信息及 block 重要性，selection 保留细节，sliding window 单独承担局部模式；三条路径通过 learned gate 组合，并复用 compression score，按 GQA 组共同选择 KV blocks（§3.2–3.3，pp.6–8）。
- GPU kernel 对 GQA 组共享加载 KV，连续 block 访问及 grid 调度服务于上述算法（§3.4，pp.8–9）。
- 通过原生训练、通用/长上下文/推理任务、训练 loss 和失败选择策略说明能力与效率的权衡（§4，pp.9–13；§6.1，pp.14–15）。

NSA 改变 attention 机制，需要训练和能力证据；当前 KDA 工作保留已发表算法，直接对标 FSA 更合适。无需为了像 NSA 而引入稀疏性、训练新模型或添加三条人为分支。

谨慎使用效率数字：NSA §5.2、Table 4（p.14）的 11.6× 是依据等价 KV 访问 token 数推导的 expected decode speedup，不是该表中的实际端到端 decode latency。FSA/NSA 的逻辑访存模型也带有配置与分布假设，不能直接作为硬件 counter 证据。FSA Appendix E 的公式给出 FLOPs 比值 (4g+2)/32，g=8 时为 1.0625，故不应照搬其“所有 g≤8 均降低 FLOPs”的无条件表述。

## 2. 我们现有设计的真实内容

对 canonical FP32 state S[V,K]，既有 KDA chunk 算法的 outgoing update 为：

S_out = S_in diag(d) + Delta^T W，W_j = k_j ⊙ product(alpha_u, u>j)。

当前实现的 intervention 是：

1. reverse channelwise decay scan 不生成完整 FP32 weighted-key 矩阵，再交给通用转换/packing，而是直接写 BF16、pair-interleaved 的 AMX B operand；
2. gather/convert Delta 的列作为 A，以 Delta^T W 的方向，直接累加至 indexed canonical FP32 state；
3. integrated core 还将 canonical state 的转置读需求直接 gather-pack 成 incoming operand。这一实现可能比 materialized transpose + contiguous pack 更慢，不能只按消除矩阵个数评价设计。

实现依据：`kda_system.cpp` lines 32–47 为普通 packing/helper；lines 183–196 为 canonical incoming gather；lines 240–261 为 integrated direct outgoing；lines 313–363 为 standalone outgoing。standalone Direct64 与完整 core/layer 的 C32/SIMD policy 是不同的固定候选，不得互换结果。

**当前贡献可以是一个深度充分的数据流设计，无需新的 tile 指令 microkernel。** oneDNN BRGEMM 已经优化矩阵执行，研究 producer 与 state interface 仍有价值。但 chunk KDA 数学、canonical [V,K] state、generic fusion、packing、CPU KDA 和 in-place ownership 都不能单独充当新颖性。

当前没有消除所有 scratch。共用 Scratch 在 C64 仍约 520 KiB/worker，standalone 也会初始化部分不再作为 FP32 operand 使用的数组。8 KiB tile bank 与 64 KiB state 的大小关系说明 blocking 必要，但不能单独证明 GPU 执行方式不适合 AMX。

## 3. 按设计深度逐项对照

| 维度 | FSA/NSA 提供的可借鉴依据 | 当前工作 | 判断 |
|---|---|---|---|
| 精确的失配 | FSA：GQA 组小，padding/冗余访问；NSA：不同阶段与共享 KV 的需求 | host channelwise producer、BF16 packing 和状态方向的额外工作已识别 | 问题可信，尚缺预测收益的模型 |
| 中央设计 | FSA 改变 batching/loop order；NSA 三分支共同服务于信息与硬件效率 | reverse decay 直接生成 packed operand，canonical destination | 已有具体核心，可继续做深 |
| 新问题的闭环 | FSA 显式处理 gather、softmax、reduction、buffer | outgoing 提升，incoming gather 可抵消；共用 scratch、任务粒度未优化 | 最明显的设计缺口 |
| 总代价分析 | 辅助 kernel 一并纳入，说明何时划算 | 有 phase elapsed、表示大小、原始 latency；没有完整 causal attribution | 消融与架构解释不足 |
| 有说服力的控制 | FSA 对同一 NSA 算法比较，同时保留 FA 参照 | 13-control CPU envelope 与 same-AMX 2×2 已有 | 较扎实，但 orientation 与融合仍绑定 |
| 准确性及实际意义 | FSA 检验训练/任务，NSA 原生训练/能力评估 | 独立 oracle、ordinary wrapper、一层 trained execution；没有多层/生成质量/SLO | 支持 kernel 原型，不支持完整 serving 承诺 |
| 可概括的适用边界 | FSA 小 GQA 组优势有明确因果解释与 fallback | H、core、图像几何已覆盖，但胜例边界主要是事后观察 | 需要可预测条件及留出验证 |

不能按设计模块数量或代码行数判断充分性。一个完整的 producer/layout insight 可以成立；反之，新增 scheduler、prefetch、NUMA 三个标题不会自动产生新颖性。

## 4. 当前证据和表述范围

主实验：七个 trained image geometries × H12/24/48/96 × 32/48/64/80/96 均衡核数 = 140 image cells，三次独立 process，各七个 randomized windows。下述值来源于 `system_evaluation_cells.csv`，不与 posthoc scaling 数据混合。

- 对 AMX-Mat-best：8/140 cells 在三次 process 比值中都 ≥1.30×。
- 对完整 13-control CPU envelope：2/140 cells 都 ≥1.30×。
- 两个 CPU 胜例实际是：**B4/T256 each/H24/32 cores**，以及 **ragged B2/T64+384/H96/32 cores**。
- 完整 KDA core 的 image-grid 比值约 0.90–1.14×；完整 trained layer 比值约 0.94–1.02×。同一强度收益尚未覆盖完整 core。

| 胜例（32 cores） | Direct64 ms，三 process 中位数 | CPU-envelope ms，三 process 中位数 | process speedup 的中位数 | 三 process 比值范围 |
|---|---:|---:|---:|---:|
| B4，T256 each，H24 | 0.413763 | 0.557968 | 1.3313× | 1.3030–1.3485× |
| Ragged B2，T64+384，H96 | 1.050793 | 1.409189 | 1.3451× | 1.3107–1.3562× |

表中 latency 中位数的商不必等于 process 比值的中位数；遵循已有统计定义。1.30× 表示执行率增加 30%，相当于 latency 减少约 23.1%。

在 H96，七图像 outgoing latency GM 从 32 cores 的 0.910 ms 降至 96 cores 的 0.633 ms，CPU envelope 从 1.134 降至 0.662 ms。收益比例收缩不代表 candidate 越跑越慢。完整 layer 的 GM 则从 304.8 增至 390.1 ms，这是另一边界上的实际扩展问题。

后验诊断测得 B1/H96 在五档核数的实际 task workers 为 32/48/48/48/96；B4/H96 为 32/48/64/77/96。B4/H96 direct scan+gather elapsed/task 从 62.3 升至 111.6 μs。可以据此提出 task granularity、gather locality、scratch lifetime 假说；没有 counters 或干预实验时不能认定 cache/LFB/带宽是根因。

完整层诊断中 KDA 只占约 1% 的 sequential layer time。该比重解释了层收益稀释，也要求论文具体说明 kernel 的使用价值。项目允许 kernel 级贡献；无需人为寻找 30% layer/e2e 门槛，但不能把 outgoing kernel 的 1.3× 写成整个 KDA 或整个 VLM 的提升。

## 5. 达到 FSA 式完整性的最小补强路线

以下为**待实施**，不属于现有贡献或结果。

### A. 先拆清 packing 与 orientation 的作用，并建立代价模型

最关键的新增控制：保持同一 canonical FP32 state、同一乘法方向 Delta^T W、同一 chunk 和 SIMD/BF16 数值路径，只改变：

- 普通 FP32 W materialization → 独立转换/packing；
- reverse scan → 直接 packed W。

两者都应采用优化过的 conversion/packing，避免依靠一个低效 pack 基线制造收益。随后单独比较 materialized/state orientation 与直接 canonical accumulation；如有耦合，则明确解释而非硬拆成独立百分比。

现有 Mat/Direct × AMX/capped-ISA 2×2 可保留，它回答“收益是否只有硬件启用造成”，但不能回答“两个设计机制各贡献多少”。generic packing、canonical layout 同样可以帮助普通 SIMD CPU，必须检验 AMX 的 crossover 改变了什么。

代价模型需覆盖 producer、convert/pack、state reads/writes、chunk-local coefficient/solve、matrix compute、padding/tails、allocation/zero fill 和 scheduling；区分逻辑 bytes、cacheline 请求、实测 cache/DRAM traffic 与 critical-path latency。被消除的 FP32 矩阵仍可能被 zero-fill，不能把表示大小直接计为当前实现的流量收益。

输入包括局部 H、Dk/Dv、stream length 分布、chunk、active tasks 和实际 worker count。先预测有益区间，再用未参与调参的图像/批量/长度进行验证。处理失败预测与 regressions。

### B. 再决定以完整 KDA 还是 outgoing kernel 为贡献边界

完整 KDA 路线：联合 producer/output/incoming/outgoing 需要的 Delta/state 方向，考虑 blockwise transpose+pack 与 scalar gather 的成本，在 FP32 canonical persistent state 前提下管理 packed snapshot 的失效和 lifetime。不能维护未同步的 BF16 persistent state 冒充精度等价。输入状态读取与输出状态更新都应落在同一完整数据流中，避免 outgoing 的节省被 incoming 新开销吞掉。

kernel-only 路线也成立：将贡献精确限定为 channelwise recurrent outgoing-state update，强化受控 packing/layout insight、成本模型及多种真实调用几何。完整层负责证明嵌入性与诚实报告稀释，不能把其微小收益包装成完整 KDA 加速。局部 kernel 的实际收益区间可以窄，但必须有合理、可验证的选择依据。

### C. 仅在因果证据支持时增加并行和 scratch 机制

比较同样任务边界的调度粒度及 outgoing-only scratch 复用，解释 task-worker staircase。KDA 沿 token 维有状态依赖，不能简单把一条 stream 的不同 chunks 并行。新增并行维度需有数学独立性，拆开 state value rows 还必须分析 Delta 依赖和 producer 复制成本。

32/48/64/80/96 cores 继续均衡分配于三个用户指定物理域，head counts 继续按正常 local geometry 表达。TP/collective 仍是部署背景，不计作贡献。测 p50/p95 task/invocation latency 之前需声明 workload 和统计单位，不能把 process range 当 request-tail SLO。

### D. 正确性和模型证据与声称匹配

当前 BF16 temporary operand/FP32 persistent state 路径不是 bitwise exact 的 GPU KDA。需测试弱/强/混合 channel gates、长时间 retained state、chunks/tails，以及若干真实 consecutive layers 的误差传播。参数较小且采用同一算子的可运行模型可用于生成或任务对比；否则报告真实连续层和明确受限的 logits/task 检查，不重复单层权重假装完整模型。

已保持算法时不需要重复 NSA 的大规模原生预训练。若扩展到 AMX qualified serving/SLO，则另外需要真实 tokenizer/vision/decoder scheduler、生成 512/1024 tokens、可行的完整 hybrid history、预设 SLO 和质量证据。operator 的 128K/256K predetermined replay 不能代替。

## 6. 新颖性与论文定位

建议 research question：

> 对具有 channelwise decay 和持久状态的现代 recurrent attention，如何联合组织 SIMD producer、AMX operand 格式和 state consumer，使矩阵加速的收益不会被重排与准备成本抵消？

当前已支持的范围：KDA outgoing producer 在特定 image-burst/local-head/core 几何下的直接 packed construction。待补强范围：预测适用边界、独立机制归因、完整 recurrence 中 representation lifetime 的闭环。

FSA/NSA 是设计方法上的参照，不是 KDA 的直接 latency baseline。它们计算稀疏 softmax；CACPU 计算 causal softmax。不能把不同算子强行跑在 KDA 输入上，再声称“技术失败”。需要比较可迁移的 batching/blocking/packing/layout 策略，以及实现同一 KDA 语义的当前 AMX/普通 CPU 方案。Kimi Linear/FLA/FlashKDA、普通 CPU KDA、Chorus、InfAMAX、SMEPilot 等仍决定机制层面的 novelty boundary。InfAMAX full text 未获取，实施层重合仍未排除。

“AMX 与 GPU 不同”是背景，GPU 本身也会因 shape 不同需要重设计——FSA 对 NSA 已展示这一点。论文贡献应落在**具体 workload/operator 的执行假设与 AMX 的 producer/state 成本发生冲突，并有新的数据流设计及证据解决它**。当前 same-AMX CPU controls 证明材料化选择的代价，不是对完整 GPU kernel 移植的复现，不能泛化为所有 GPU-oriented kernels 不适合 AMX。

VLM 的 practical anchor 是 pinned K3 中的现役 KDA 和图像带来的 burst/ragged grouping；KDA 数学同样存在于 LLM。需要展示真实视觉输入造成的调用几何，避免把“加入图片”当作算子新颖性。当前主 workload 是 deterministic generated images，不是 production trace。

## 7. 文稿核查更正及来源

本次逐条核对发现 `paper/evaluation_results.source.tex` Q1 把两个 robust CPU wins 都写成 B4/H24/H96。`system_evaluation_cells.csv`、`balanced_summary.json` 与原始 head-shape medians 一致显示，正确两例为 B4/H24 与 ragged B2/H96，均 32 cores。数量仍为 2/140，结论强度不变。此次只纠正描述，不修改任何 benchmark observations。

PDF 和文本位于 `reports/kda_system/design_comparison/`；下载与 hash receipts 在 `retrieval.json`：

- FSA PDF SHA256: `99d1901195cdb660a8a03f22e95b72c835a7353974fe3451ceee287b383ca418`（第一次连接失败，第二次成功）。
- NSA PDF SHA256: `2314e53e3c122a839b14724e4a5096a208f0317d02cca21cc6962e52e070c74e`（第一次成功）。

当前代码：`research/kda_system/kda_system.cpp`。文稿：`paper/main.source.tex`、`paper/evaluation_results.source.tex`。实验：`system_evaluation_cells.csv`、`primary_latency_medians.csv`、`latency_audit.json`、`scaling_diagnostic/RESULTS.md`。本次 review 的建议不是已实施功能。
