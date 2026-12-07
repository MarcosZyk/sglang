# KDA 的算法流程与现有 GPU kernel 设计

更新：2026-11-10。本文围绕 serving 所需的 forward：长序列 prefill/extend 的 chunk 路径，以及单 token/短追加的 recurrent 路径。数学公式与实际 kernel 分工分别讨论；GPU 细节来自下列源码快照，不包含新的性能测量。

## 1. KDA 维护的是 key→value 的递归记忆

Kimi Delta Attention（KDA）将 Gated DeltaNet 的 head-wise 遗忘扩展为 channel-wise 遗忘。它通过固定大小的矩阵状态保存 key–value 关联，并用当前 token 的预测误差更新状态。

本文采用与 SGLang 状态池相同的矩阵方向：

- 每个 sequence/head 有一个状态 $S_t\in\mathbb{R}^{D_v\times D_k}$，记作 `[V,K]`。
- $q_t,k_t\in\mathbb{R}^{D_k}$，$v_t,o_t,\delta_t\in\mathbb{R}^{D_v}$。
- $\alpha_t\in(0,1]^{D_k}$ 是逐 key channel 的遗忘系数；$\beta_t\in[0,1]$ 是每个 token/head 的写入强度。
- 下式中的 Q/K 已完成归一化；query 的 scale 吸收到 $q_t$ 中。原论文使用 `[K,V]` 的转置记号，数学等价。

逐 token 的算法是：

$$
R_t=S_{t-1}\operatorname{diag}(\alpha_t),
$$
$$
\widehat v_t=R_t k_t,\qquad
\delta_t=\beta_t(v_t-\widehat v_t),
$$
$$
S_t=R_t+\delta_t k_t^\top,\qquad o_t=S_tq_t.
$$

顺序为：**按 channel 遗忘 → 预测当前 key 对应的 value → 写入预测误差 → 从更新后的状态读取输出**。

这里写入的是 $\delta_t$，不是原始 $v_t$。如果已有记忆已经能预测 $v_t$，写入幅度就很小；如果预测错误，则进行纠正。以 $\tfrac12\|R_tk_t-v_t\|^2$ 为目标，其关于状态的梯度为 $(R_tk_t-v_t)k_t^\top$，所以 delta 写入也可以解释为一次在线梯度更新。

将更新合并，可以看到 KDA 的结构化状态转移：

$$
S_t=S_{t-1}\operatorname{diag}(\alpha_t)
(I-\beta_tk_tk_t^\top)+\beta_tv_tk_t^\top.
$$

它同时包含对角遗忘和低秩纠错。KDA 的因果性来自状态递推，而不是计算完整的 $\operatorname{softmax}(QK^\top+\mathrm{mask})V$。

单个 KDA head 的持久状态大小是 $D_vD_k$，不随历史长度增长。逐 token 的核心运算量为 $O(D_kD_v)$。完整 hybrid 模型还可能包含 softmax attention 层及其 KV cache，因此固定状态的结论对应 KDA 层。

### Gate 和模型边界

在所检查的 SGLang 实现中，普通 log-gate 激活为

$$
\ell_t=-\exp(A_{\log})\operatorname{softplus}(a_t+\mathrm{bias}),\qquad
\alpha_t=\exp(\ell_t).
$$

safe-gate 版本使用

$$
\ell_t=b\,\sigma\!\left(\exp(A_{\log})(a_t+\mathrm{bias})\right),\qquad b<0,
$$

将 log decay 限制在 $[b,0]$。$\beta$ 由 sigmoid 激活。Kernel 经常在 log2/exp2 空间累计 gate，以避免直接连乘和减少指数运算成本。

完整 KDA 模块还包括 QKV/gate 投影、短卷积等输入处理，以及输出 gated RMSNorm 和线性投影。下文的 $O$ 是 KDA core 的 attention output，不是整层最终的 $W_o$ 投影结果。FlashKDA deep-dive 中的 “output projection” 在 K2 源码中对应 core readout 矩阵乘法，并不包含模型的 $W_o$。

## 2. Chunk 算法：将逐 token 依赖转为三角系统

取一个长度为 $C$ 的 chunk，局部 token 编号为 $1,\ldots,C$，初始状态为 $S_{\mathrm{in}}$。短尾块将 $C$ 替换为实际长度。所有 gate 乘积均逐 channel 计算：

$$
p_i=\prod_{u=1}^{i}\alpha_u,\qquad
p_{ij}=\prod_{u=j+1}^{i}\alpha_u.
$$

空乘积为 1。把 token 向量按行堆叠为矩阵，定义

$$
\bar K_i=k_i\odot p_i,\qquad \bar Q_i=q_i\odot p_i,
$$
$$
L_{ij}=\begin{cases}
\beta_i\langle k_i,k_j\odot p_{ij}\rangle,&j<i,\\
0,&j\ge i,
\end{cases}
$$

以及 $B_\beta=\operatorname{diag}(\beta_1,\ldots,\beta_C)$。

### 2.1 Incoming 与 chunk 内纠错：求出真正的 Delta

展开逐 token 状态更新得到

$$
\delta_i+\sum_{j<i}L_{ij}\delta_j
=\beta_i(v_i-S_{\mathrm{in}}\bar K_i).
$$

所以

$$
(I+L)\Delta=B_\beta(V-\bar K S_{\mathrm{in}}^\top),
$$

其中 $\Delta\in\mathbb{R}^{C\times D_v}$ 是实际写入误差。$I+L$ 为单位下三角矩阵，可以通过三角求解或其等价的 inverse/factorization 计算。

GPU split 路径会进一步把它分解为

$$
M=(I+L)^{-1},\qquad U=MB_\beta V,\qquad Z=MB_\beta\bar K,
$$
$$
\Delta=U-ZS_{\mathrm{in}}^\top.
$$

**M/U/Z 不依赖 incoming state，所有 chunk 可以提前并行生成；真实 Delta 必须在获得该 chunk 的 incoming state 后才能生成。** 因而 “先 solve，然后再 incoming” 是实际 GPU split 路径的合理执行顺序。不能把预处理的 U 当成 Delta。

源码常把上式的 Z 命名为 `w`；本文使用 Z，避免与 outgoing 的尾部加权 key 混淆。

### 2.2 Readout：生成 chunk 内每个 token 的输出

定义因果系数

$$
F_{ij}=\begin{cases}
\langle q_i,k_j\odot p_{ij}\rangle,&j\le i,\\
0,&j>i.
\end{cases}
$$

则

$$
O=\bar Q S_{\mathrm{in}}^\top+F\Delta.
$$

第一项读取 chunk 之前的记忆；第二项读取本 chunk 截至当前 token 的纠错写入。这里的 $F$ 是 $C\times C$ 的局部因果系数，不是完整序列的 softmax attention matrix。

### 2.3 Outgoing：把本 chunk 的写入汇总为下一个 chunk 的状态

定义每次写入到 chunk 末尾所剩的 key 权重

$$
W^{\mathrm{end}}_j=k_j\odot\prod_{u=j+1}^{C}\alpha_u.
$$

则

$$
\boxed{S_{\mathrm{out}}=S_{\mathrm{in}}\operatorname{diag}(p_C)
+\Delta^\top W^{\mathrm{end}}.}
$$

维度为 $(D_v\times C)(C\times D_k)\to D_v\times D_k$。

**Outgoing 是 KDA 中的状态汇总阶段，不是独立的另一种 attention。** 它消费已经计算出的 Delta，更新后续 chunk/decode 需要的 recurrent state。只有 outgoing 的加速，不能直接解释为完整 KDA 的同等加速，因为 gate、三角系统、incoming 和 readout 也占时间。

### 等价性与运算规模

证明思路是将第 i 个 token 的状态展开为衰减后的 incoming state 加上此前各次 delta 写入，再分别代入 value prediction、query readout 和 chunk 末尾状态。三组公式因此保持同一个因果递推语义。

已对 $T=137$、$D_k=7$、$D_v=11$、$C\in\{1,7,16,64\}$ 做 FP64 等价性检查，包含非零初始状态、逐 channel gate 和短尾块。输出与末态最大绝对误差均小于 $4\times10^{-16}$。这是公式验证，不是 BF16 GPU/AMX 数值精度或性能验证；记录见 `reports/kda_system/algorithm_gpu_review_20261110/chunk_equivalence_fp64.json`。

主要 dense 运算的每 chunk 规模可写为

$$
O\!\left(CD_kD_v+C^2(D_k+D_v)+C^3\right).
$$

固定 C 时随输入长度线性增长。增大 C 可减少 chunk 数和状态更新次数，但会增加局部系数、三角处理、工作空间和数值重缩放成本，因此 chunk 大小是设计参数。

## 3. GPU 方案 A：FLA / SGLang 的 Triton chunk 路径

所检查的 SGLang `chunk_kda_fwd` 使用 **C=64**，chunk 内按 **16-token 子块**组织部分计算。

逻辑流程如下，逻辑阶段不等于固定数量的 CUDA launches：

```mermaid
flowchart LR
  G[Gate 激活与前缀和] --> P[各 chunk 并行构造 L/F 与 M/U/Z]
  P --> H[沿 chunk 顺序生成 Delta 并更新状态]
  H --> O[各 chunk 并行 readout]
  H --> S[最终状态池]
```

1. Gate 激活与 chunk-local prefix sum，可融合 beta 激活。
2. `chunk_kda_fwd_intra` 构造 gated KKT/QKT，处理三角 inverse，再生成 `w=Z`、`u=U`、`kg=W_end`、`Aqk=F`。
3. `chunk_gated_delta_rule_fwd_h` 沿 chunk 顺序计算 $\Delta=U-ZS_{\mathrm{in}}^\top$，并执行 outgoing；同时保存各 chunk 的 incoming-state snapshot 和 `v_new=Delta`。
4. `chunk_gla_fwd_o_gk` 读取 snapshot/Delta 并行生成 O。

### 并行映射及其代价

State kernel 默认 value tile 为 **BV=32**，grid 为

$$
\left(\left\lceil D_v/B_V\right\rceil,\ N\times H\right),
$$

其中 N 为实际 sequence 数。每个 program 拥有一组 value rows，对这组状态行顺序遍历该 sequence 的 chunks。不同 value rows 是独立的，因而可以拆成多个 program，无需跨 value row 归约。

在该路径中，运行中的 `b_h` 保持 FP32；用于独立 output kernel 的每 chunk snapshot 分配为输入 K 的 dtype，BF16 输入对应 BF16 snapshot。输出 kernel 再以 `(value tile, chunk, batch/head)` 恢复 chunk 并行性。

这个设计的取舍是：预处理和 readout 有很高的 chunk 并行度，但要将 U/Z、Delta 和状态快照等中间结果写入并再次读取全局内存。运行状态的 FP32 保持与 GEMM 所需的低精度 operand conversion 也需要分别建模。

当前代码并不是固定的“越融合越好”。它在 `B × number_of_chunks × H <= 256` 时融合部分 diagonal/recompute 工作，以减少 launches 和 HBM 往返；更大的 grid 则避免同样的融合带来过大的寄存器占用及 spilling。bounded gate 与 16-token 子块重缩放进一步影响矩阵构造的方法。

## 4. GPU 方案 B：官方 FlashKDA 的两阶段 CUDA/CUTLASS 路径

本次检查固定到 commit **d7e3b3a9f448500630fa60fb5200f4f9c9b1fc72**（2026-10-26）。其内部 **C=16**，主计算是 **K1 + K2 两个 kernel**。Varlen 入口还可能启动 tile-prefix 辅助 kernel。

SGLang wrapper 的 `_FLASHKDA_CHUNK_SIZE=64` 是它的 dispatch 长度门槛，不能据此推断 FlashKDA 内部 C=64。

```mermaid
flowchart LR
  X[Q/K/V 与原始 gates] --> K1[K1: 所有 chunk 并行归一化、gate、L/F、inverse]
  K1 --> WS[预处理 workspace]
  WS --> K2[K2: 每个 sequence/head 顺序遍历 chunks]
  K2 --> O[Readout 输出]
  K2 --> S[最终 recurrent state]
```

### K1：保留 token/chunk 并行度

Grid 为 `(total_tiles,H)`，等价于所有 sequence 的 chunk × head。执行 gate 激活、Q/K L2 norm、decay-weighted operands、局部 L/F 和 inverse。源码使用 TMA 进行异步搬运，并复用生命周期不重叠的 shared-memory buffers，提高准备阶段的资源利用率。

### K2：融合 incoming、Delta、readout 和 outgoing

Grid 为 **(N,H)**。每个 block 处理一个 sequence/head，沿 chunks 顺序执行：

$$
E=\bar K S_{\mathrm{in}}^\top,\qquad
O_{\mathrm{old}}=\bar Q S_{\mathrm{in}}^\top,
$$
$$
\Delta=M B_\beta(V-E),
$$
$$
O=O_{\mathrm{old}}+F\Delta,
$$
$$
S_{\mathrm{out}}=S_{\mathrm{in}}\operatorname{diag}(p_C)
+\Delta^\top W^{\mathrm{end}}.
$$

相比 FLA 先在 K1 形成 U/Z 的分解，这一路径在 K2 收到 state 后，直接对 residual 乘 inverse。K2 源码把它命名为 U，但该中间量在数学上是本文的 **Delta**。

这些阶段的 BF16 HMMA 使用 FP32 accumulation，生产者/消费者 warps 通过 TMA input/output pipelines 重叠搬运与计算。部分中间矩阵通过 **MOVM_T 在寄存器内转置**并重新解释为 MMA operand，避免这些阶段之间的 shared-memory 中转；状态和输入本身仍有 shared-memory 访问。

### C=16 和精度是共同设计

小 chunk 有三个直接好处：16×16 inverse 更便宜；适配 16-token MMA tile；safe gate 下更容易控制累计 decay 的数值范围。例如 natural-log lower_bound=-5 时，16-token cumulative gate 下界为 -80，BF16 指数范围可容纳相应 scale；较大 chunk 需要更复杂的重缩放。

**片上 recurrent state 存储为 BF16，状态更新先以 FP32 计算再写回 BF16。** 即使 API 接收/返回 FP32 state，当前源码也会在入 kernel 时转为 BF16、在出 kernel 时扩展回 FP32。因此外部 state dtype 不等于内部 recurrence 保持 FP32；与 AMX 比较时，应明确完整的精度策略。

当前公开 API 约束包括：BF16 Q/K/V/g/beta，Dk=Dv=128，safe gate，SM90+、CUDA12.9+。其低层矩阵乘法使用 SM80-style BF16 HMMA，但 TMA 等设施仍使整个实现要求 SM90+。这是 forward/inference 方案。

官方解释曾尝试 monolithic fusion，但把准备工作绑到 N×H 的递推 grid 会损失大量 chunk 并行度，所以最终拆为两阶段。其设计目标是保留阶段各自的并行轴，同时融合真正共享状态和 Delta 的阶段。

## 5. GPU 方案 C：Blackwell 专用路径

当前本地 SGLang 还包含 NVIDIA、PTX 和 FlashInfer KDA prefill backend。

- NVIDIA vendored 路径采用 C=64，持久化准备/inverse 管线及 recurrent/readout 管线。其 K4 源码将 FP32 recurrent state 保存在 TMEM，并使用 `tcgen05`、TMA 和 warp 分工。准备与 inverse 的管线可能有额外 launches，不应简化为固定两个 kernel。
- PTX 路径使用 C=64、Dk=Dv=128、SM100a/SM103a，入口说明按负载选择 fused long-sequence 路线或两次主 launch 的多 head/多 sequence 路线。这里检查了接口与 dispatch，未对其完整 CUDA/PTX 实现作逐指令审计。
- FlashInfer prefill wrapper 调用 `recurrent_kda(..., backend="cute-dsl")`，面向 SM100/SM103。其全部内部 kernel 结构未在本轮展开。

这些 backend 的 wrapper 还有 shape bucket、workspace、safe-gate 等条件，未命中时回退到 Triton。NVIDIA/PTX 路径使用 `[K,V]` 状态，其 wrapper 可能在边界物化转置；FLA 与官方 FlashKDA 可以直接使用 `[V,K]`。所以全状态转置是部分 backend 的接口代价，而非所有 GPU KDA 必有的开销。

## 6. Decode：短追加使用直接 recurrent kernel

对于 T=1 或短追加，逐 token 递推通常比准备 chunk inverse 更合适。所检查的 packed decode 路径融合 packed QKV extraction、Q/K L2 norm、gate/beta 激活、state update 和 readout。

工作拆分为 sequence/head/value-row tiles，使用向量计算和 warp reductions；它不自动等同于 prefill 的大块 Tensor Core GEMM。SGLang 可以选择专门的 CUDA `kda_packed_decode` 或 Triton fallback。

## 7. 对 AMX 设计的直接启发

算法相同，执行接口不同。GPU 用 warp 协作制造 MMA fragments，部分矩阵可以在寄存器内转置，并利用 shared memory/TMA/TMEM 维持计算流水。AMX 的 tileload 从内存取得操作数，BF16 右操作数需要符合 dot-product 的成对布局；CPU SIMD 负责 gate、转换及 packing，cache 承接这些结果。因此应该显式优化每个矩阵的生产方式和复用路径，而不是只复制 GPU 的 launch/fusion 边界。

可按以下三个问题组织我们的 architectural design：

1. **Operand 生产与复用。** Incoming、Delta 与 outgoing 需要怎样的 transpose/convert/pack？哪些 weighted-key 结果可在同一 gate scan 中产生并复用？要计入生产 operand 的耗时，而不只计入 AMX matrix multiply。
2. **状态与工作集。** 为不同 value-row task 维护怎样的 state/scratch，使 state、packed operands 和中间矩阵适配各级 cache？如何在 FP32 recurrence 与 BF16 operand 之间安排转换？这与 FlashKDA 的 BF16 resident-state 策略不同，需要独立精度证据。
3. **并行供给与 chunk 选择。** 有多少独立 sequence/head/value-row tasks，能否填满 32–96 核？C/Bv 如何共同影响 task 数、packing 摊销、三角系统成本和 cache 容量？FLA/FlashKDA 的 C=64/16 是其 GPU 设计结果，不是 AMX 的预设最优值。

评估边界应分别写清：outgoing 子阶段、完整 KDA core、包含 projections/conv/norm 的整层、完整 model/serving。通过分阶段耗时与固定公平修复的 baseline 衡量设计效果。

## 8. 来源与可追溯记录

1. Kimi Linear 论文：<https://arxiv.org/abs/2510.26692>。本项目已保存的机制摘录：`reports/kda_system/narrative_literature_20261106/sources/kimi_linear_mechanisms.txt`。
2. FLA：<https://github.com/fla-org/flash-linear-attention>。本次具体执行分析以已安装的 SGLang vendored FLA 源码为准，不把 upstream 分支描述替代本地实际代码。
3. 官方 FlashKDA deep-dive，固定 commit：<https://github.com/MoonshotAI/FlashKDA/blob/d7e3b3a9f448500630fa60fb5200f4f9c9b1fc72/docs/20260420-flashkda-v1-deep-dive.md>。
4. FlashKDA launch 源码：<https://github.com/MoonshotAI/FlashKDA/blob/d7e3b3a9f448500630fa60fb5200f4f9c9b1fc72/csrc/smxx/fwd_launch.cu>，C=16 在 line31，K1/K2 主 launch 在 line172/206。
5. FlashKDA K2 源码：<https://github.com/MoonshotAI/FlashKDA/blob/d7e3b3a9f448500630fa60fb5200f4f9c9b1fc72/csrc/smxx/fwd_kernel2.cuh>，FP32→BF16 state 在 line267–303，Delta/readout/outgoing 在 line533–724，BF16→FP32 final state 在 line804 之后。
6. 本地源码快照、GitHub fetch/commit 记录及每文件 SHA256：`reports/kda_system/algorithm_gpu_review_20261110/`，其中 `source_receipts.json` 固定文件身份。安装目录缺少可发现的 SGLang distribution metadata，因此本轮不据此推断版本号。

关键 SGLang 快照入口（均相对上述 review 目录的 `sglang_source/`）：

| 入口 | 核查内容 |
|---|---|
| `kernels/ops/attention/fla/kda.py:1147` | C64、gate、intra、state、output 的实际调用链 |
| `kernels/ops/attention/fla/chunk_intra.py:930` | BT=C，BC=16 子块 |
| `kernels/ops/attention/fla/chunk_delta_h.py:167` | 顺序遍历 chunks；FP32 b_h |
| `kernels/ops/attention/fla/chunk_delta_h.py:397` | input-dtype snapshots、value-row grid |
| `kernels/ops/attention/fla/kda.py:881` | readout 的 value/chunk/head grid |
| `kernels/ops/attention/fla/fused_recurrent.py:519` | packed decode，CUDA 或 Triton dispatch |
| `srt/layers/attention/linear/kernels/kda_flashkda.py:10` | wrapper 的 C64 长度门槛及直接 `[V,K]` state 接口 |
| `srt/layers/attention/linear/kernels/kda_nvidia.py:48` | backend 边界状态转置 |
| `kernels/ops/attention/linear/kda_nvidia_prefill/fuse_k4_only_persistent.py:32` | FP32 TMEM resident state、tcgen05/TMA |
| `srt/models/kimi_linear.py:500` | 完整模块的前后处理与 core 边界 |
