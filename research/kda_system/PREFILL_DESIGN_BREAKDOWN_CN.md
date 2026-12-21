# Prefill Kernel 设计细化与 §4.2 拆解讨论稿（供 Coding 同学评审与实验拆解）

- **对应代码分支**：`research/amx-kda-decode-layer-20261208`（基于 `research/amx-kda-clean-20261207`）
- **对应核心源码**：`native/prefill_private.cpp`、`native/cache_helpers.inc`、`native/prefill_shared.cpp`、`native/prefill_c64.cpp`
- **代码层评审与实施方案**：[PREFILL_ABLATION_IMPLEMENTATION_CN.md](PREFILL_ABLATION_IMPLEMENTATION_CN.md)。包含三次增量主对照、可选诊断开关、调度公平性，以及现有二进制的 spill 和工作集核查；以下内容仍为最初讨论稿。
- **文档目的**：记录论文 **Section 4（AMX-Native KDA Prefill Design）** 的**三段式**重组思路，重点细化 **§4.2（单核 AMX 微架构与缓存协同设计）** 的 hardware-centric 拆解方案，供 coding 同学结合真实底层实现评审**哪些子设计最硬核、如何做公平干净的代码与消融拆解、以及哪些实证收益站得住脚**。

---

## 一、论文“三段式”整体定位（Intro ↔ §4 ↔ §5.3 对齐）

2026-12-21 最新约定：主 ablation 只呈现 GPU flow → naive head 内执行 → architecture-aware 单核执行 → head 内多核并行，四节点对应三次增量。寄存器循环、operand 布局、3-BRGEMM、C64→C32 与 W1→W8 等调优统一组成 §4.2 的单核优化包，以完整包的直接净收益衡量；各单点无需独立显著或各占一个主表节点。§4.3 保持第二步的 C/W 与微内核策略，只增加 value 分片和任务分配。单项关闭仅在需要解释具体问题时使用，实施细节以链接的最新方案为准。

主文现已聚焦 **AMX CPU Prefill**（Decode 完整移至 Appendix）。为了让 **Intro 的 3 条贡献、§4 的 3 个小节、§5.3 的消融实验** 一一对应，§4 拟按以下三段式呈现：

| 小节 | 定位 | 针对的 AMX CPU vs. GPU 硬件差异 | 核心贡献边界 |
|---|---|---|---|
| **§4.1 宏观数据流**<br>*Head-Owned Chunk-Serial Recurrence* | 跨 chunk 算法与数据流重构（算什么、不存什么） | GPU 需数千 warp 隐藏延迟 → 拆 chunk 求 $\mathbf{A}^{-1}$ + HBM 存 $O(L)$ snapshots；CPU 核数少 + 2 MiB Private L2 + 较低 DDR5 带宽 (P1) | 单核独占整 head 64 KiB FP32 state，沿 chunk 顺序递推，直接消除 $\mathbf{A}^{-1}$、$\mathbf{U}/\mathbf{Z}$ 重算与 $O(L)$ snapshots |
| **§4.2 单核微架构协同（本文档重点）**<br>*AMX-Native Single-Core Execution* | **面向 AMX 核内微架构的计算与缓存协同设计**（单核如何跑满） | GPU 统一寄存器/SMEM；AMX CPU **ZMM 与 TMM 物理分离且经 L1D 以 VNNI 交互 (P2)** + **48 KiB 12-way L1D / 2 MiB Private L2 (P3)** | 按硬件层级由内向外：ZMM 寄存器协同 → 零拷贝 SIMD-to-AMX 桥接（含 3-BRGEMM 融合）→ L1/L2 精确工作集与无冲突分块 |
| **§4.3 多核无同步扩展**<br>*Sync-Free Value-Dimension Splitting* | 面向粗粒度 CPU 核数的并发扩展（如何填满 64 核） | GPU 硬件 launch 廉价；CPU 软件 OpenMP barrier 昂贵、核数与 $H$ 同量级 ($P{=}64, H{=}32$) (P1) | 沿独立的 $D_v$ 维做 $P_v{=}2$ 零同步切分（$32\to 64$ worker），并显式讨论 Private L2 Prep vs. Shared Prep 的 L2/L3 权衡 |

> **刻意剔除出 §4 贡献的内容（不稀释 hardcore 叙事）**：`ScopedFTZ`（MXCSR 反正规数标志）、`thread_local WorkerScratch` 零分配复用、`activation pool`、`MoE workspace`、线程绑核实现等，均属于干净的公共工程底线（放在 §5.1 Implementation 一笔带过），**不作为 §4.2 的设计贡献展开**。

---

## 二、§4.2 核心拆解：面向 AMX 核内硬件的三层协同设计

消除两个宏观 Tax 只是第一步；把重构后的混合 Vector–Matrix 循环搬到单个 AMX 核上跑，会直接撞上 GPU 上不存在的三道微架构边界。建议按**物理存储层级由内向外**拆解为三个紧密耦合的设计模块：

### 2.1 寄存器级 Vector 协同（Inside AVX-512 ZMM）
解决“去掉 $\mathbf{A}^{-1}$ 后的串行三角求解停顿”与“重复衰减计算”：

1. **24-ZMM 双三角系数联算（Joint Register-Resident Coefficient Construction）**
   - **源码位置**：`native/cache_helpers.inc:L84-L124`（`kc_coeff_regs`）
   - **核心设计**：不同于 GPU 分别计算 KK 和 QK 两个 Gram 矩阵（或反复物化衰减 key），将当前 token $i$ 的 $\mathbf{q}_i$、$\mathbf{k}_i$ 及逆向累积衰减向量 $\mathbf{e}_{j\to i}$ 常驻在 **24 个 ZMM 寄存器**（各 8 个）中，沿 $j = i \to 0$ 反向单遍扫描；每步在寄存器内计算一次衰减键 $\mathbf{k}_{j\to i} = \mathbf{e}_{j\to i} \odot \mathbf{k}_j$，**同时驱动 $\mathbf{A}_{\text{qk}}$ 和 $\mathbf{A}$ 两条 FMA 归约链**，避免重复衰减与中间矩阵写回。
2. **寄存器驻留前代三角求解（Register-Resident Direct Forward Substitution）**
   - **源码位置**：`native/cache_helpers.inc:L53-L83`（`kc_solve_128`）、`native/prefill_private.cpp:L1940-L1964`（`solve64`）
   - **核心设计**：替代 $\mathbf{A}^{-1}$ 后，行间 $r=1\dots m$ 存在严格串行依赖，但行内 $D_v$ 列完全独立。将活跃行 $\boldsymbol{\delta}_r^\top$ 常驻于 8（或 $P_v{=}2$ 下 4）个 ZMM 寄存器，把 BF16 $\mathbf{V}_c$ 加载转 FP32、残差 $\beta_r(\mathbf{v}_r - \mathbf{x}_r)$ 与广播减乘（`vfnmadd231ps`）全部在寄存器内完成，整行收尾后仅写回一次，消除行间 L1 读写停顿并暴露 4–8 条独立 FMA 流水线。

### 2.2 零拷贝 SIMD-to-AMX 桥接（Across the L1D / VNNI Boundary）
解决 AMX CPU 最核心的核内硬件约束——**AVX-512 ZMM 与 AMX TMM 寄存器组物理分离，必须经由 L1D 以 paired-BF16 VNNI 布局交换数据**：

1. **4-GEMM → 3-BRGEMM 垂直融合与原地累加（Fused 3-BRGEMM & In-Place Accumulation）**
   - **源码位置**：`native/prefill_private.cpp:L1966-L1993`（`consume`）
   - **核心设计**（顺带修正当前论文草稿写“4 次 AMX GEMM”的不准确表述）：
     - **BRGEMM #1（合并入态乘）**：在准备阶段将 $\bar{\mathbf{K}}$ 与 $\bar{\mathbf{Q}}$ 直接垂直堆叠为 $[2m, D_k]$ 矩阵 `p.rb`，**用 1 次 AMX BRGEMM（$(2m, R_v, D_k)$）共用同一份打包好的 $\mathbf{S}^\top$（`z.state_b`）同时产出 $\mathbf{X}$ 和 $\mathbf{Y}$**，把状态打包与加载开销减半；
     - **BRGEMM #2（原地读出累加）**：$(m, R_v, C)$ readout 使用 `add=true`，通过 AMX FP32 累加器直接叠加到 `z.inter` 下半区的 $\mathbf{Y}$ 上；
     - **BRGEMM #3（原地状态更新）**：就地对 FP32 `state` 乘以块尾衰减 `p.tail` 后，$(R_v, D_k, C)$ state update 使用 `add=true` 直接原地累加回 FP32 `state`，零额外加法 pass。
2. **零拷贝 Fused VNNI Operand Producers（消除独立转换与重排 pass）**
   - 通用 GEMM 需要“先物化 FP32 → 再转 BF16 → 再做 VNNI pack”；我们的 AVX-512 producer 将数学变换与 AMX 物理布局融合进同一遍寄存器循环，直接写入热 L1D：
     - **堆叠 $\bar{\mathbf{K}} / \bar{\mathbf{Q}}$ 直产**（`kc_incoming_bf16`，`cache_helpers.inc:L125-L132`）：单遍前向累积衰减直接写出 BF16 `rb`，同时保留归一化 FP32 向量供 `kc_coeff_regs` 复用；
     - **寄存器内 $16\times 16$ 块转置 + VNNI 配对直产 $\mathbf{S}^\top$ 与 $\boldsymbol{\Delta}^\top$**（`pack_state_rows` / `blocked_delta`，`prefill_private.cpp:L158-L165, L1220-L1231`）：连续加载 FP32 行块，在 16 个 ZMM 寄存器内完成 $16\times 16$ 转置并经 `unpack/permute` 直接输出 paired-BF16 VNNI 布局（无分散列加载、无 FP32 转置中间缓冲）；
     - **逆向双行扫描直产 VNNI 尾键 $\mathbf{W}$ + 同步产出 $\mathbf{c}_m$**（`paired_weight`，`prefill_private.cpp:L172-L190`）：每次配对两行 $(j, j{+}1)$ 直接生成 AMX $B$-operand 交错布局，并顺带累加 chunk 总衰减向量 `tail` ($\mathbf{c}_m$)。

### 2.3 缓存层级预算与无冲突驻留（48 KiB 12-way L1D & 2 MiB Private L2）
把抽象的“L1/L2 局部性”落成精确的硬件容量与相联度账本：

1. **L1D 12-way 无冲突分块（$C{=}64 \to 32$）**
   - 在 $D_v{=}128$（步长 8 cache line）下，同一列片段只映射到 48 KiB 12-way L1D 的 8 个 set。摆脱 GPU 为压缩 snapshot 对大 chunk 的依赖后，将 $C$ 从 64 收紧至 32，使 $\boldsymbol{\Delta}$ 从 32 KiB 减半至 16 KiB（每 visited set 仅 4 行 $< 12$-way，无需 padding 即零冲突），为 AMX tile 与 state 留足 L1D 空间。
2. **单核精确 Working-Set 账本（以 `C=32, R_v=64, W=8` 为例）**

| 单核数据结构 | 组成明细 | 精确字节 | 驻留层级 |
|---|---|---:|---|
| Persistent State Slice $\mathbf{S}$ | FP32 $[64, 128]$（整 head 为 64 KiB） | **32 KiB** | L1D / Private L2 |
| Active Consume Scratch (`RowWork`) | `state_b`(16) + `delta_b`(4) + `delta_t`(4) + `inter`(16) + `delta`(8) | **48 KiB** | L1D / Private L2 |
| Active Prep Scratch (`PrepWork`) | 归一化 FP32 `q, k, alpha`(48) + `coeff`(4) | **52 KiB** | L1D / Private L2 |
| Bounded Window (`W=8` × `Prepared`) | 单 chunk `rb`(16)+`wb`(8)+`a`(4)+`coeff`(2)+`tail`(0.5) = **30.5 KiB** | **244 KiB** | Private L2 |
| **单核总工作集（$O(1)$，与 $L$ 无关）** | — | **~376 KiB** | **< 19% 的 2 MiB Private L2** |
| *对比：GPU-flow 跨阶段 $V_{\text{mat}}$* | *序列线性 $O(L)$ 中间缓冲 + snapshots* | *360 MiB (4K) – 2.88 GiB (32K)* | *溢出 128 MiB L2 与 504 MiB L3* |

3. **有界准备/消费窗口（$W=8$）**：在时间上解耦 AVX-512 密集的 `PrepWork`（52 KiB）与 AMX 密集的 `RowWork`（48 KiB + state），避免逐 chunk 交替造成 L1D 互相驱逐，同时把缓冲封顶在 $O(W)=O(1)$（不声称减少 $W\times$ 逻辑 state I/O）。

---

## 三、需要 Coding 同学协助评审与确认的 4 个具体拆解问题

请 coding 同学结合当前 `native/` 代码和干净隔离实验环境，帮我们评估以下 4 个问题，确保**论文怎么拆、代码和消融实验就能怎么严格对上**：

### 问题 1：§4.1（宏观数据流）与 §4.2（单核微内核）如何做最干净的拆解对照？
- 目前 `G → S64` 一次性同时切换了“宏观数据流重构（§4.1）”和“单核微内核（§4.2 的 24-ZMM 联算、寄存器前代求解、3-BRGEMM 合并、Fused VNNI producers）”，导致仅看 `G → S64 → S1 → S2 → S3` 时，§4.2 里最硬核的几项微内核贡献都被埋在第一跳里了。
- **请评估**：
  - 方案 A（**留一法 / Leave-one-out 微消融**，类似早期 `tab:micro-detail`）：在当前最优单核实现上，逐项关闭（或替换为朴素参考实现）：
    1. 24-ZMM 联合系数构造 → 分离计算 $\mathbf{A}$ 与 $\mathbf{A}_{\text{qk}}$；
    2. 寄存器驻留前代求解 → 普通行循环读写内存；
    3. 3-BRGEMM 融合 + Fused VNNI producer → 4 次独立 GEMM + 先写 FP32 再独立 pack；
    4. $C{=}32$ vs $C{=}64$（以及窗口 $W$）。
  - 方案 B（**递增叠加链**）：构造一个朴素但无低级 bug 的 `Chunk-Serial-Naive`（只改数据流，不融合 3-BRGEMM、不手写 VNNI producer/寄存器求解），依次叠加 §4.2.1 → §4.2.2 → §4.2.3 → §4.3。
  - **请反馈**：哪种拆解在代码改动最小、基线最公平（不人为造慢基线）的前提下，最能把 §4.2 的真实贡献清晰量化出来？

### 问题 2：核实每个子项在最新干净环境下的真实净收益（尤其排查 `W=8`！）
- 在 `results/STOPPED_PROGRESS_CN.md` 的 2 加载 SMT 隔离数据里，修复 `S1/S2` 绑核后观察到一个重要信号：**`W1 → W8 (S1 → S2)` 在 8K 仅 `+3.9%`，但在 16K (`0.952×`) 和 32K (`0.936×`) 反而是轻微负收益**！
- **请评估**：
  1. 在当前干净隔离环境（固定 `P=64`、均衡绑核）下，**`W=8` 相对 `W=1` 到底还有没有稳定的正收益**？如果在 16K/32K 确实是负收益，我们是否应该果断去掉/降级 $W=8$（主线直接用 `W=1`，单核总工作集甚至能从 376 KiB 进一步降到 **~162 KiB**！），不要把一个实测不赚钱的参数包装成核心设计？
  2. 上述 **24-ZMM 系数联算、寄存器前代求解、3-BRGEMM 合并、Fused VNNI producer、$C{=}64{\to}32$** 五项里，每一项在代表性负载（如 8K/16K）下的真实净收益大约是多少？请帮我们排序，论文只重点展开**真正有实证净收益**的设计。

### 问题 3：微架构硬事实核查（避免出现类似之前 Decode `q` 寄存器 spill 的意外）
1. **`kc_coeff_regs` 寄存器压力核查**：`q0..q7` + `k0..k7` + `e0..e7` 已占 24 个 ZMM，加上循环内 `aq`、`ak`、`w` 和加载临时量，请抽查编译出的 `.so` 反汇编，确认 `kc_coeff_regs` 是否真能零 spill（或有无显著栈 spill，以免论文写“完全寄存器驻留”被反汇编打脸）。
2. **BRGEMM 形状与 `tdpbf16ps` 核对**：确认 `pv=1`（`R_v=128`）和 `pv=2`（`R_v=64`）下 3 个 BRGEMM 调用均实际走 oneDNN AMX `tdpbf16ps` JIT microkernel。
3. **Working-Set 字节核对**：核实 `Prepared`、`RowWork`、`PrepWork` 在实际编译结构中的 `sizeof` 与 64B 对齐，确保 §4.2 表格里的每个字节数精确无误。

### 问题 4：消融公平性前置核对（`S64` 绑核残留）
- 此前代码 review 发现 `native/prefill_c64.cpp:L3062-L3071` 仍保留按 `domain` 重排线程的历史逻辑（导致 `P=64` 下 `S64` 的 32 个 head 挤在 `22/10/0`，而 `S1/S2` 已修成 `11/11/10`）。在评估 `C=64 → 32` 的净收益前，建议先对齐两者的核分布，避免把绑核差异混入 $C=32$ 的微架构收益。
