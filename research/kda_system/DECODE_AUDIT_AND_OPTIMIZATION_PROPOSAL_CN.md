# AMX CPU KDA Decode 基线规范（干净 GPU 迁移版）与定制化优化方案

> **适用分支与范围**：基于 `research/amx-kda-graph-ab-20261130` 当前代码、`head_graph_ablation_20261201` 真实 A3B serving 剖析数据，以及 SGLang v0.5.23 真实 GPU Decode 参考实现（`causal_conv1d_update` + `fused_recurrent_kda_packed_decode` + `layer_norm_gated_fwd_kernel`）。目标负载锁定为 **A3B (`H=32, D=128`)、64 物理核、SGLang 默认串行 Prefill + 纯 Batch Decode (`B = 1..16`, 等长 `L = 1`)**。
>
> **核心原则**：**严格区分“实现粗糙 / 非忠实移植”与“面向 AMX CPU 的定制化架构设计”**。先构建一个**干净、良好实现的 GPU 3-Kernel CPU 忠实迁移版（`D-Base`）**作为官方 `1.00×` 基线，再在此之上叠加我们的定制化设计（`D1` / `D2`）进行公平对比，**既不拿工程清理冒充设计收益，也不把架构设计误归为实现粗糙**。

---

## 1. 现状剖析：为什么当前 Decode 路径不能直接当公平基线？

在 `head_graph_ablation_20261201/summary.json`（`detail_decode`，A3B layer 1，B1/H32/D128，64 物理核，**31 步 DECODE 累计**）中，现有 `kda_graph_ab_v2.cpp` decode 路径耗时如下：

| 阶段 | 31 步合计中位数 | 单步均值 | 占 KDA Operator | 占完整 Layer（55.95 ms） |
|---|---:|---:|---:|---:|
| `short_conv::decode` | **3.88 ms** | **125 µs** | **43.7%** | 6.9% |
| `gated_norm` (`output_norm_stage`) | **1.81 ms** | **58 µs** | **20.4%** | 3.3% |
| `recurrence` (`kda_cache_vecnorm mode=2`) | **1.61 ms** | **52 µs** | **18.1%** | 2.7% |
| `gate_beta` (`gate_stage`) | **1.47 ms** | **47 µs** | **16.6%** | 2.6% |
| `operator_prepare` | 0.11 ms | 3.5 µs | 1.2% | 0.2% |
| **KDA Decode Operator 合计** | **~8.88 ms** | **~286 µs** | **100%** | **~15.8%** |

对照 SGLang v0.5.23 真实 GPU Decode 实现（`kda_triton.py`、`fla/fused_recurrent.py:L213-L267`、`fla/fused_norm_gate.py:L27-L120`），GPU 侧实际是 **3 个干净的 fused Triton kernel**，而不是当前 CPU 路径里这些碎片化 eager 算子：
1. **GPU Kernel 1 — `causal_conv1d_update`**：单 kernel 融合 4-tap 卷积 + bias + `SiLU` + 原地更新 `conv_state` → 写出 BF16 `conv_out [B, 3*H*D]`；
2. **GPU Kernel 2 — `fused_recurrent_kda_packed_decode`**：单 kernel **已经融合了** `Q/K/V` 切片 + `Q/K L2 norm` + `raw_gate`（softplus/safe sigmoid）与 `raw_beta`（sigmoid）激活 + `BV=32` 2D-tile 状态递推 → 写出 BF16 `core_out [B, H, 128]`；
3. **GPU Kernel 3 — `layer_norm_gated_fwd_kernel`**：单 kernel 融合 FP32 RMSNorm + `weight/bias` + `sigmoid(raw_norm_gate)` → 写出最终 BF16 `output [B, H*128]`。

---

## 2. 严格划界：哪些是“实现粗糙（修进基线）”，哪些是“定制设计（归入优化）”？

### 2.1 纯实现粗糙 / 非忠实 GPU 移植问题（**全部先在 `D-Base` 里修干净，不计为设计收益**）

1. **`short_conv::decode` 未忠实实现 GPU Kernel 1**（[direct_short_conv.cpp:L163-L223](short_conv_20261127/direct_short_conv.cpp#L163-L223)、[kda_graph_ab_v2.cpp:L96-L101](gpu_graph_ab_v2_20261201/kda_graph_ab_v2.cpp#L96-L101)）：
   - `B <= 3` 时 `grain = B*C+1` 强行单线程执行；
   - 每步 `capture_history` 堆分配 `std::vector<float>`（144 KiB）标量拷贝 `conv_state`、标量卷积写临时 FP32 `raw`、单线程标量回写 `conv_state`、尾部又多调两次独立 `at::silu_` 和 `.to(BF16)`（多引入 2 道 GPU 原本不存在的全局 OpenMP barrier）。
2. **`gate_stage (is_decode)` 未忠实实现 GPU Kernel 2 的内置融合**（[kda_graph_ab_v2.cpp:L162-L174](gpu_graph_ab_v2_20261201/kda_graph_ab_v2.cpp#L162-L174)）：
   - 真实 GPU Decode **不存在独立的 `gate_stage` kernel**（已在 `fused_recurrent_kda_packed_decode` 内融合）；当前 CPU 路径却拆成 10+ 个 eager ATen 算子并每步重复算 `dt_bias.to(kFloat)` 与 `A_log.to(kFloat).exp()`。
3. **`output_norm_stage (is_decode)` 未忠实实现 GPU Kernel 3**（[kda_graph_ab_v2.cpp:L229-L242](gpu_graph_ab_v2_20261201/kda_graph_ab_v2.cpp#L229-L242)）：
   - 真实 GPU 是单趟 fused kernel；当前 CPU 路径拆成 12+ 个 eager ATen 算子（甚至对 `x.to(kFloat)` 调了两遍 `xf`/`xf2`！），并每步重复做 `weight/bias.to(kFloat)`。
4. **热路径无意义的堆分配与清零**（[kda_cache.cpp:L21, L261, L269](cache_tuning_20261111/kda_cache.cpp#L261-L269)、[kda_gpu_port_v7.cpp:L452, L474](gpu_graph_cpu_baseline_v7_20261201/kda_gpu_port_v7.cpp#L448-L475)）：
   - `kda_cache.cpp` `mode=2` 在每步 `parallel_for` 内每线程堆分配/释放 3 个 `Scratch` `std::vector<float>(128)`（`q/k/e`），以及 `kda_gpu_port_v7::decode` 每线程堆分配 `std::vector<float> tile(BV*D)`，应改为栈上 `alignas(64)` 数组或复用缓冲；
   - 每步 `at::zeros` 清零整张即将被完全覆写的输出张量（仅需对无效 `slot == -1` 置零，与 `flow_empty_output` 一致）；
   - 基础标量循环（如 BF16↔FP32 转换、逐元素 `exp`/`conv`/`norm`）在 `D-Base` 中同样应使用干净的 AVX-512 向量化实现，避免用“标量代码 vs 向量化代码”制造虚高加速比。

---

### 2.2 干净良好实现的 GPU 3-Kernel CPU 迁移基线规格（`D-Base`，官方 `1.00×` 对照）

`D-Base` 严格忠实于 SGLang v0.5.23 GPU Decode 的 **3-Kernel 数据流、Grid 切分与计算顺序**，同时具备**干净的 C++ / AVX-512 工程质量**（零每步堆分配、层常量 FP32 预缓存、无多余 eager 派发）：

1. **Stage 1（忠实迁移 GPU `causal_conv1d_update`）**：
   - 1 次 OpenMP 并行区，AVX-512 向量化完成 4-tap conv + bias + `SiLU` + 原地更新 `conv_state`，直接输出 BF16 `conv_out [B, 3*H*D]`（预分配 workspace 复用）。
2. **Stage 2（忠实迁移 GPU `fused_recurrent_kda_packed_decode`）**：
   - 1 次 OpenMP 并行区，严格保留 GPU 的 **`grid = (NV = D/BV = 4, N*H)`（`BV = 32`）切分**；
   - 每个 `(iv, n, h)` task 忠实执行 GPU Kernel 2 的内置逻辑：读取 `conv_out` 中的 `Q/K/V`、做 `Q/K L2 norm`、计算 `raw_gate`（softplus/safe sigmoid）→ `alpha = exp(g)` 与 `beta = sigmoid(raw_beta)`（复用预缓存 FP32 `exp(A_log)` 与 `dt_bias`），**然后按 GPU 的 2D Tile-First 顺序对 `[BV=32, D=128]`（16 KiB）块依次执行 `decay` → `dot(k)` → `rank-1 update` → `dot(q)`**（向量化 AVX-512 实现，无 `malloc`，但保留 GPU 的 2D tile 组织与更新后再 `dot(q)` 的依赖顺序），写出 BF16 `core_out [B, H, 128]`（预分配 workspace 复用）。
3. **Stage 3（忠实迁移 GPU `layer_norm_gated_fwd_kernel`）**：
   - 1 次 OpenMP 并行区，按 `B * H` 行单趟 AVX-512 完成 FP32 RMSNorm + 预缓存 FP32 `weight/bias` + `sigmoid(raw_norm_gate)` → 向量化写出最终 BF16 `output [B, H*128]`。

> **为什么 `D-Base` 是无懈可击的公平基线？**
> 它清掉了全部工程粗糙（eager 拆碎、单线程陷阱、重复 `to(kFloat)`、每步 `malloc`、标量转换），**保留下来的恰好就是 GPU 架构本身强加的 3 个结构特征**：① 3 个独立 kernel 间的 3 次全局并行区/barrier 与中间张量落盘；② `BV=32` 拆碎 head 导致的同 head 4 份重复 norm/gate 计算与无法无同步融合 `gated RMSNorm`；③ 面向 GPU 256 KiB 寄存器堆的 2D Tile-First 状态遍历与串行 `S_new · q` 读出顺序。

---

## 3. 面向 AMX CPU 的定制化 Decode 设计优化（`D-Cand`）

**物理前提（Intra-Kernel 局部性）**：A3B 每步生成会流式读取 ~6 GB MoE/投影权重，**每次进入 Decode kernel 时 `kda_state` 必然已被洗出 L2/L3、处于冷 DRAM 状态**；同时负载为纯 Batch Decode（`B = 1..16`, `L = 1`），`B = 2, 4, 8, 16` 时 `B × 32` 严格为 64 核整数倍，不需要跨 request 复杂调度。

在 `D-Base` 之上，我们的定制化设计包含两项与 Prefill 对称的核心优化：

### 3.1 Design D1：Whole-Head 无栅栏垂直融合（3 个全局 Barrier → 1 个）

- **本质硬件差异**：GPU 受寄存器与 SM 并发限制，必须按 `BV=32` 把单个 head 拆成 4 个独立 Block，打破了 `D=128` head 边界，导致沿完整 `D=128` 规约的后置 `gated RMSNorm` 在结构上无法无同步融进 Kernel 2；而 CPU 单核拥有 **2 MiB 私有 L2**，轻松容纳整颗 head（`64 KiB` KDA state + `1.5 KiB` conv state + 栈上向量），保持 **`1 Core = 1 Whole Head`** 时，`conv`、`gate/norm`、`KDA core`、`gated RMSNorm` **拥有 100% 一致的 `(n, h)` 归属边界**。
- **定制设计**：
  - 整个 KDA Decode Operator 压进 **1 次 OpenMP 并行区、0 内部 barrier**；
  - 每个 `(n, h)` 由同一核在栈/L1 内一气呵成执行：
    1. Head-Local AVX-512 `short_conv + SiLU`（仅处理该 head 对应的 `3×128` 通道，原地滚动更新 `conv_state`，直接产出栈上 `q/k/v`）；
    2. Head-Local AVX-512 `Q/K L2 norm` + `gate/beta` 激活（**只算 1 遍**，消除 GPU `BV=32` 的 4× 重复计算）；
    3. 1D Row-Streaming 状态更新（见 D2），产出栈上 `out_f32[128]`；
    4. Head-Local AVX-512 `gated RMSNorm`（128 维全在本核栈内，**零跨核归约**），8 条 `_mm512_cvtneps_pbh` 直接写出最终 BF16 `output`。
  - **零中间张量落内存**：`conv_out` 与 `core_out` 彻底留在 L1/寄存器内（提供 `preserve_bf16_round` 开关用于对照是否保留中间 BF16 截断点以验证数值等价）。
  - **活跃核数匹配**：`B >= 2` 用满 64 核（静态分配 `B * 32` 个 Whole-Head）；`B = 1` 默认 32 核保 Whole-Head 无同步融合（另配对测试 `B = 1` 下 64 核 `RV=64` + 轻量 2 核平方和交换，以冷 DRAM 实测为准）。

### 3.2 Design D2：1D Row-Streaming 1-Pass 寄存器常驻 + Readout-Algebra + 多行展开/预取

- **本质硬件差异**：GPU 单 SM 拥有 **256 KiB 寄存器堆**（容得下 `16 KiB` 2D tile `b_h[32, 128]`）；x86 CPU 单核只有 **32 个 ZMM 寄存器 = 2 KiB**（差 128×），照搬 2D Tile-First 必然溢出到 L1 并退化为 4 趟内存遍历；且 x86 AVX-512 水平归约 `_mm512_reduce_add_ps` 延迟高，单核需靠乱序 ILP 隐藏而非 GPU 的海量 warp 切换。
- **定制设计**：
  1. **1D Row-Streaming（严格 1-Read + 1-Write）**：循环反转为逐 `v` 行流式推进——单行 128 个 FP32（512 B）驻留 **8 个 ZMM `live[0..7]`**，从冷 DRAM 直接拉进寄存器完成 decay / dot / update 后一次性写回，最大化硬件流式预取与 MLP；
  2. **Readout-Algebra（打断 AVX-512 水平归约串行关键路径）**：预计算标量 `kq = dot(kn, qn)`，在第一遍 `live = state[v] * alpha` 时**并行发射** `pred = dot(live, kn)` 与 `old_out = dot(live, qn)`（保持同样的 `1 mul + 3 FMA`，把第二次水平归约彻底移出 `delta` 关键路径），随后仅做无归约依赖的 `live += delta * kn; store` 并以 `out[v] = old_out + delta * kq` 出结果；
  3. **2-Row Unroll + 软件预取**：同时推进 `v` 与 `v+1` 两行（占 16 个 ZMM，远低于 32 ZMM 上限）重叠两行的冷 DRAM load、FMA 与水平归约延迟，并配 `_mm_prefetch` 预取后续冷状态行。

### 3.3 `B = 8..16` 大 Batch 的 NUMA 放置核查
- `B = 16` 时单层冷状态读写达 `64 MiB`，进入 DRAM 带宽主导区。验证 `kda_state` pool 是否跨多 NUMA/物理域均匀放置，避免全落到单 Socket 内存控制器。

---

## 4. Coding Worker 验证与实验计划

### Step 1：数值正确性验收
- 覆盖 `B ∈ {1, 2, 4, 8, 16}`、`H=32, D=128`、normal gate（`lower_bound=NaN`）与 safe gate（`lower_bound=-5.0`）、非零初始 `conv_state / kda_state`、`slot == -1`、以及连续 32 步 decode 递推；
- 验证 `D-Base`、`D-Cand1`、`D-Cand2`（含 `preserve_bf16_round` 对照）与当前 `kda_graph_ab_v2` 及 FP64 oracle 的 `output / conv_state / kda_state` 数值一致性，以及 A3B serving 32/32 输出 token IDs 完全一致。

### Step 2：冷缓存独立算子配对消融（`B = 1, 2, 4, 8, 16`，64 物理核）
> **强制冷缓存协议**：每次计时迭代前必须用 **> 2×L3（建议 ≥ 512 MiB）的 flush buffer** 刷冷 L2/L3（或跨总 footprint > 2×L3 的多组 state slots 轮转），**严禁在热 L2/L3 循环里报 Decode 加速比**。

计时边界统一为**完整 KDA Decode Operator**（从 `mixed_qkv, raw_gate, raw_beta, raw_norm_gate` 到最终 `normed output` 及更新后的 `conv_state / kda_state`），3 独立进程配对窗口：

| 实验组 | 配置说明 | 角色与目的 |
| :--- | :--- | :--- |
| **`D-Legacy`** | 现行 `kda_graph_ab_v2` decode（`short_conv + gate + core + norm`） | 仅作工程改造前的历史诊断参考（**不作为论文设计加速比的分母**） |
| **`D-Base`（官方 1.00× 基线）** | **干净良好实现的 GPU 3-Kernel CPU 迁移版**（Stage1 融合 AVX-512 conv+SiLU → Stage2 融合 gate/norm + `BV=32` 2D Tile-First core → Stage3 融合 AVX-512 gated RMSNorm；零 `malloc`、预缓存 FP32 常量） | **公平 GPU-Flow CPU 迁移基线（1.00×）** |
| **`D-Cand1`（`D-Base` + D2）** | 保留 3 个 stage，仅把 Stage 2 内部替换为 **D2（1D Row-Streaming 1-Pass + `readout-algebra` + 2-row unroll/prefetch）**（附 `style=0` vs `style=2`、`unroll=1` vs `2` 消融） | 精确隔离 **D2（寄存器堆微架构适配）** 的纯设计收益 |
| **`D-Cand2`（D1 + D2 最终候选）** | **D1（Whole-Head 垂直融合，3 barrier → 1）+ D2**（`B=1` 附 32 核 vs 64 核对照；`B=8,16` 附 NUMA 放置对照） | 精确测量 **D1 + D2** 相对公平基线 `D-Base` 的纯设计收益，并报告实测有效 DRAM 带宽（GB/s） |

### Step 3：真实 A3B Serving 端到端验证（`B = 1, 4, 8, 16`）
- 在 SGLang A3B 串行 Prefill + 纯 Batch Decode（32 output tokens）下，对比 **`D-Base` vs `D-Cand2`**（可附 `D-Legacy` 历史参考），按 `METRIC_CONTRACT.md` 汇报完整七项指标、`detail_decode` 细分耗时与 A/A 偏差（目标 ≤ 5%）。
