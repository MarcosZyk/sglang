# KDA 的 GPU / AMX CPU 机制模型

本轮把机制模型作为正文设计的主线。模型保持同一 KDA 算法，分别建模 GPU cooperative tile 执行与 AMX CPU 的 producer/format/state/task 边界。GPU 模型是未校准的结构模型；CPU 模型有任务结构检查、有限的跨 campaign latency 检查和新的同方向控制。数学模型本身不是录用保证，也不是新的 attention 算法。

既有代码与主实验早于本轮建模。本轮正式化其设计依据，新增控制的预测、范围和源码在计时前冻结。不能把本轮模型写成历史上选择 C32/C64 的自动优化器。

## 1. 共同算子：算法不随硬件变化

单 head 的 exact recurrence：

\[
R_t=S_{t-1}\operatorname{diag}(\alpha_t),\quad
\delta_t=\beta_t(v_t-R_t k_t),\quad
S_t=R_t+\delta_t k_t^\top.
\]

持久状态为 canonical FP32 `[V,K]`；通道 gate 为 `alpha[K]`，不能假定一个 scalar gate。展开 m-token chunk：

\[
S_{out}=S_{in}\operatorname{diag}(d)+\Delta^\top W,
\qquad W_j=k_j\odot\prod_{u=j+1}^{m-1}\alpha_u.
\]

`Delta` 包含先前 solve/feedback 得出的真正 delta，不是任意 values。新 GPU/CPU 模型研究的是同一 equation 如何映射到不同的执行与表示接口。

完整数学推导和原有三角系统已放入 `paper/mechanism_chunk_derivation.source.tex`，正文保留 recurrence 与 outgoing identity。这样既有算法推导不会冒充我们的新算法贡献。

## 2. GPU 模型：tile occupancy、复用和 fragment 接口

一个 representative GPU mapping 把 state 的 value rows 分成 `rv=ceil(V/Bv)` 个独立 tile。对 uniform length L、n=ceil(L/C)：

\[
\widehat T_g(C)=\Lambda_g+
\left\lceil\frac{BH r_v}{P_g(C)}\right\rceil n\,\tau_g(C).
\]

`Pg(C)` 是整个设备的 resident thread blocks，由 registers、shared memory、线程/warp 限制共同决定。一个 tile 的 cost：

\[
\tau_g=\mathcal R^{vec}_g(F_{weight}+F_{decay},Q_{vec})+
\mathcal R^{mat}_g(F_{mm},Q_{mat})+\ell_g-\omega_g,
\quad\mathcal R(F,Q)=\max(F/\pi,Q/\beta).
\]

- useful `Fweight=2mK`；tile 的 `Fdecay=bv*K`，`Fmm=2m*bv*K`。实际 padded dimensions 的 executed FLOPs 要另外计入。
- `ell_g` 包含 fragment conversion/layout；`omega_g` 是可能的 pipeline overlap，必须测量或置零，不能假定为正。
- `Q` 包含 source、global intermediate、output 和必要的 chunk state snapshots；片上保留 state 不等于不需要 snapshots。
- producer 若被不同 value tiles 重复执行，算量也要重复计入。不能免费假定跨 CTA 的共享。

模型引出的 GPU 设计目标是：优化 tile shape/chunk 以提高矩阵利用与复用，同时控制 registers/shared-memory footprint 和 global interfaces。fusion 可以减少 memory interfaces，也可能降低 occupancy。

已读源码支持 GPU canonical state、value-tile grid、gated value/fragment transpose 邻近 `tl.dot` 的执行模式。**GPU 并不天然要求一份 FP32 state transpose**；所有 GPU 也不都生成 FP32 weighted-key 中间矩阵。这是与旧 narrative 需要区分的地方。

我们没有这组 workload 的 GPU latency、compiler register occupancy 或 overlap 数据，因此 `Pg, pi, beta, omega` 保留为符号参数。不能插入 peak FLOPs 就宣称 GPU/CPU speedup 或 H20 parity。

## 3. AMX CPU 模型：SIMD producer、内存 operand 和 state owner

当前 BRGEMM 调用消费已经准备好的 memory operands。CPU 完成 channel scan、BF16 conversion 和 pair-interleaved B construction，随后进入 matrix execution。这个 producer→consumer dependency 是实现接口的性质，不是 AMX 与 AVX 不能并行的硬件规定。

对 J=BH 个 sequence/head tasks，当前 contiguous OpenMP partition：

\[
G=\left\lceil J/P\right\rceil,\quad
A=\left\lceil J/G\right\rceil\le P,
\]

\[
\widehat T_{CPU}^s(C)=\sigma(P)+
\max_{a<A}\left[a_0(C)+\sum_{j\in I_a}\tau_j^s(C,A)\right].
\]

- `sigma` 是线程进入/调度等成本，`a0` 是每 callback 的 scratch setup。
- 每 task 的 `tau` 包含 ordered chunks 的 producer/format、state decay、TMUL 和 invocation-level state layout。
- 不同 region 使用不同有效 rates；向量/shuffle、cache interface 和 TMUL 不能共用 peak FLOPs 作为唯一解释。
- ragged 输入使用最大 assigned work，不使用所有 tasks 的平均数替代 critical work。
- 普通 SIMD recurrence 不支付 AMX format 准备，但逐 token 遍历 state；短输入是否用 AMX 要比较完整路径。

例如 B1/H96，P=32/48/64/80/96 时：G=3/2/2/2/1，A=32/48/48/48/96。64 和 80 nominal cores 没有产生更多 useful callbacks。B4/H96 则为 A=32/48/64/77/96。这是 task-grain 模型直接预测的，不需要预先假定 cache/带宽饱和。

64 KiB head state 超过 8 KiB tile bank，但可以驻留 CPU caches。不能把这一容量差直接当成 DRAM bottleneck 的证据。

## 4. 两个模型的区别如何引出设计

| 决策 | GPU 模型中需要考虑 | AMX CPU 模型中需要考虑 |
|---|---|---|
| producer 与 matrix 接口 | tile 内 gate/convert/fragment mapping、global intermediate 和 occupancy | SIMD 生成 memory-resident BF16/VNNI operand 的成本 |
| state 方向 | fragment transpose 与片上资源，不必有 FP32 全矩阵 transpose | invocation-level transpose/restore、canonical gather 与 GEMM orientation 的总成本 |
| chunk C | tile utilization、reuse、register/shared-memory residency | state/call amortization、packing、coefficient/solve、scratch 和 tails |
| 并行度 | resident CTAs、value-tile grid 与重复 producer | independent sequence/head supply、ceil partition 和最长 assigned work |

当前设计不是“GPU 用 K-first，CPU 用 V-first”：GPU 已经支持 canonical state。差异在于**GPU fragment interface 的低成本操作，映射到当前 CPU memory/BRGEMM interface 后可能变成额外的 memory representation passes**。

### 4.1 Representation crossover

在 full-chunk stream 中，original Mat control 的 full FP32 weighted-key/delta matrices 增加 `8L(K+V)` logical write/read bytes。state 的 transpose+restore 增加 `16VK` logical bytes，**每 invocation/head 一次**。因此一个条件化 cost approximation：

\[
\widehat T_{Mat}-\widehat T_{Direct}\simeq
\frac{8L(K+V)}{\beta_{tmp}}+\frac{16VK}{\beta_x}
-L\phi(H,C,A)-\delta_{mm}.
\]

`phi` 包含 direct 额外的 gather、pair staging、转换和 state-access 差异，`delta_mm` 允许两种 matrix orientations 有不同成本。避免的接口成本大于新增成本时，direct path 才预测有益。

这支持两项联合选择：reverse scan 直接生成 BF16/VNNI B；把乘法方向选为 `Delta^T W`，使 BRGEMM 写入持久 canonical FP32 state。

还有三个不能省略的成本：

1. current direct 实现仍临时存放 odd weighted row，source-level transient read/write 是 `8*floor(m/2)*K` bytes；不能描述为完全 register-only。
2. padded materialized helper 在 tail 仍 pack C rows，full-matrix passes 为 `4*(m+C)*K`，而不是所有 tail 都精确等于 `8mK`。
3. common Scratch 与 zero-fill 保留在所有路径里；不存在“取消矩阵就自动取消全部 allocated/DRAM bytes”的推断。

短 stream 的 state-interface 成本相对 `2LVK` outgoing FLOPs 更大；在同样总 token 数下，多 stream 有更多 independent states 和 task supply。这给视觉 burst/ragged grouping 一个具体机制依据，而不是把 modality 本身当作 novelty。

### 4.2 Chunk 和完整 KDA 的状态读取

对当前完整 core，在长 stream、有效 rates 局部稳定的条件下：

\[
\widehat\tau_{core}^s/L\simeq c_0+\gamma_s/C+\nu_s C,
\qquad C_s^*=\sqrt{\gamma_s/\nu_s}.
\]

`gamma/C` 是固定大小 state-format/call 每 chunk 支付后得到的摊销项；chunk-local coefficient/solve 有 `Theta(C^2(K+V))` 工作，得到 per-token `nu*C`。这使完整 core 的 C 不能简单追求越大越好。只有 outgoing stage 没有 solve term；它能偏向更大 C，直到 padding/footprint 改变 rates。

canonical incoming `S^T` gather-pack 每 chunk 支付；若比 contiguous pack 额外贵 `gS`，完整 core 增加约 `(L/C)*gS`。这会抵消 outgoing 的 invocation-level state/interface 节省。模型因此指导**联合选择 incoming/outgoing 的 state interface**，而不是规定每一处 transpose 都要消除。

当前固定 C32/SIMD core 与 C64 outgoing policy 保持不变。我们没有校准 `gamma,nu` 来宣称它们已被模型证明最优。新 packed state snapshots、paired-register scan、scratch reuse 或细粒度 row scheduling 是下一轮待验证设计，不能算成已实现贡献。

## 5. 与数值机制一致的理论边界

exact recurrence 可以写成：

\[
S_t=S_{t-1}A_t+\beta_t v_t k_t^T,
\quad A_t=diag(\alpha_t)(I-\beta_t k_tk_t^T).
\]

在 `norm(k)<=1, beta∈[0,1], alpha∈[0,1]` 条件下，`norm2(A_t)<=max(alpha_t)<=1`。若每一步的 representation/arithmetic perturbation 是 Et，则：

\[
\|\widehat S_T-S_T\|_F\le
\|\widehat S_0-S_0\|_F\prod a_t+
\sum_j\|E_j\|_F\prod_{u>j}a_u.
\]

它说明局部 state 扰动如何传播；有 uniform forgetting 且局部扰动 bounded 时得到几何级数界，weak gate 时仍可线性增长。它不是全模型 logits/VQA 质量证明，且需要相同的 keys/gates/values。FP32 gate/normalization 和 BF16 operands 的差异必须保留。数学与 source-level cost derivations 在 appendix 给出。

## 6. 本轮验证结果及它带来的归因修正

新 campaign：15 processes，四种 trained geometries（两个输入 × H24/H96），C16/32/64，32/48/64/80/96 balanced cores，8,100 original timing windows。新增 mode5 只 materialize weighted keys；state direction、Delta gather、BRGEMM、scratch、精度与 Direct 相同。三个 chunk 都验证 bitwise 相等，并通过 12 组独立 FP64 nonzero-state/tail checks。

在 C64 的 20 个 cell，W-only materialized/Direct 的 median ratios 为 **0.988–1.047×**。这个新结果说明：**较大的 original-Mat/Direct gain 不能全部归于 weighted-key fusion**；它还包含 Delta materialization、state access 与 matrix orientation 的共同变化。这些剩余因素仍需独立分析。原始 13-control CPU envelope 的含义保持明确，它不是包括所有新开发 ablations 的无限“best CPU”。

任务模型吻合 1,680 个已记录 profile windows 的 callback count/task partition。CPU latency sanity check 用旧 diagnostic repetition0 校准每个 core budget 的两个 nonnegative 参数（总共 10 个），用本轮新 campaign 的 120 个 process medians 验证：median APE **8.24%**，p95 **19.52%**，worst **34.58%**。calibration 已包含相同 geometries，属于跨 campaign/repetition 验证，**不能称为 unseen-shape generalization**；也没有分别辨识各层 bandwidth 或 compute rates。

新数据与原始主实验保持分开。所有新 window、latency、prediction、hash、mode5 source 和 numerical checks 均位于 `reports/kda_system/mechanism_model/`。已发表/主测 kernel source 和 binary 未变。

## 7. Paper 的组织与下一轮准则

正文按以下主线组织：共同 KDA 机制 → GPU execution model → AMX CPU execution model → representation/chunk crossover → 当前设计 → 机制验证 → 原有完整 evaluation。

重要公式在正文，完整 identity、error bound、资源/traffic 假设、控制表格和 calibration 边界在 appendix。abstract/intro 同步强调 two mechanism models 和 operand/state interface；不再把大部分收益单独归于 W fusion。

下一轮新增设计需先声明：改变了哪个 model term、预计在哪些 L/H/P/C 区间获益、是否增加 incoming/scratch/precision 开销、采用哪些独立 controls；再冻结预测并实验。模型是约束设计和证据的工具，不能用公式修饰一个已经被新控制削弱的单因素归因。
