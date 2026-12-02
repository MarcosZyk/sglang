# AMX CPU KDA Decode 现状审计与定制化优化方案

> **适用分支与范围**：基于 `research/amx-kda-graph-ab-20261130` 当前代码与 `head_graph_ablation_20261201` 真实 A3B serving 剖析数据，面向目标负载 **A3B (`H=32, D=128`)、64 物理核、SGLang 默认串行 Prefill + 纯 Batch Decode (`B = 1..16`, 等长 `L = 1`)**，系统梳理现有 Decode 实现的粗糙点，并给出供 coding worker 实现与验证的定制化设计方案。

---

## 1. 现状数据定位：Decode 耗时到底花在哪？

在 `head_graph_ablation_20261201/summary.json`（`detail_decode`，A3B decoder layer 1，B1/H32/D128，64 绑定物理核，**31 步 DECODE 累计**）中，完整 KDA Decode 算子的细分耗时如下：

| 阶段 | 31 步合计中位数 | 单步均值 | 占 KDA Operator | 占完整 Decoder Layer（55.95 ms） |
|---|---:|---:|---:|---:|
| `short_conv::decode` | **3.88 ms** | **125 µs** | **43.7%** | 6.9% |
| `gated_norm` (`output_norm_stage`) | **1.81 ms** | **58 µs** | **20.4%** | 3.3% |
| `recurrence` (`kda_cache_vecnorm mode=2`) | **1.61 ms** | **52 µs** | **18.1%** | 2.7% |
| `gate_beta` (`gate_stage`) | **1.47 ms** | **47 µs** | **16.6%** | 2.6% |
| `operator_prepare` | 0.11 ms | 3.5 µs | 1.2% | 0.2% |
| **KDA Decode Operator 合计** | **~8.88 ms** | **~286 µs** | **100%** | **~15.8%** |

对比层内其他部分（31 步合计）：`MoE/FFN` 22.36 ms、`input_projection` 9.99 ms、`output_projection` 3.07 ms。

**两个扎眼的反常现象**：
1. **外围占比畸高**：真正需要搬运冷 DRAM 状态（`4 MiB/step`）的 `recurrence` 只占整个 KDA Decode 算子的 **18.1%**，其余 **~82%（7.16 ms / 31 步）** 全被 `short_conv`、`gate_beta`、`gated_norm` 的粗糙实现和多道全局 OpenMP barrier 吃掉；一个仅处理 12K 通道的 4-tap 深度卷积居然跑出 **125 µs/step**（是整个 KDA recurrence 核心的 2.4 倍！）。
2. **核心本身几乎没有拉开与 GPU-flow 基线的差距**：在 `head_graph_ablation_20261201/REPORT_CN.md` 中，31 步 `decode-kernel` 里 GPU-flow V7 为 **1.52 ms**，AMX head-owner（`mode=2`）为 **1.46–1.50 ms**（仅 ~1.04×，未过 A/A 门槛）。

---

## 2. 当前 Decode 实现的 6 处具体粗糙点（逐行审计）

### 2.1 `short_conv::decode`（最大拖累，`125 µs/step`）
源码：[short_conv_20261127/direct_short_conv.cpp](short_conv_20261127/direct_short_conv.cpp#L163-L223)、[gpu_graph_ab_v2_20261201/kda_graph_ab_v2.cpp](gpu_graph_ab_v2_20261201/kda_graph_ab_v2.cpp#L96-L101)
- **小 Batch 强行单线程**：`grain = B<=3 ? B*C+1 : ...` 导致 `B = 1..3` 时卷积循环退化为单核执行；
- **4 趟冗余拷贝与标量循环**：
  1. `capture_history`（L179）：每步堆分配 `std::vector<float>(B * 3 * 12288)`（~144 KiB），标量跨步（`c*s1 + j*s2`）读取并转换 `conv_state`；
  2. 主卷积循环（L186–197）：无显式 AVX-512 向量化，写出临时 FP32 张量 `raw`（48 KiB）；
  3. `store_states`（L198–220）：再次单线程标量跨步回写 `conv_state`；
  4. **尾部两次独立 PyTorch/OpenMP 派发**（L221–222）：`at::silu_(raw)` 与 `raw.to(at::kBFloat16)` 各自触发一次 64 核 OpenMP 全局 barrier 与新张量分配。

### 2.2 `output_norm_stage (is_decode)`（`58 µs/step`）
源码：[gpu_graph_ab_v2_20261201/kda_graph_ab_v2.cpp](gpu_graph_ab_v2_20261201/kda_graph_ab_v2.cpp#L229-L242)
- 未复用 `forward_workspace`，而是连跑 **12+ 个独立 eager ATen 算子**（甚至 `L231-232` 对 `x.to(at::kFloat)` 连调了两遍 `xf` 和 `xf2`！）；
- 每个 decode step 重复执行 `weight->to(at::kFloat)` 与 `bias->to(at::kFloat)`，并触发多次 64 核全局 OpenMP barrier，只为处理 `4,096` 个元素（16 KiB）。

### 2.3 `gate_stage (is_decode)`（`47 µs/step`）
源码：[gpu_graph_ab_v2_20261201/kda_graph_ab_v2.cpp](gpu_graph_ab_v2_20261201/kda_graph_ab_v2.cpp#L162-L174)
- 同样未复用预分配缓冲，连跑 **10+ 个独立 eager ATen 算子**；
- 每个 decode step 重复执行 `dt_bias.to(at::kFloat)` 与 `A_log.to(at::kFloat).exp()`，触发多道全局 OpenMP barrier。

### 2.4 Active Decode Core（`kda_cache_vecnorm.reference`, `mode=2, tune=447`，`52 µs/step`）
源码：[cache_tuning_20261111/kda_cache.cpp](cache_tuning_20261111/kda_cache.cpp#L18-L22)、[L261-L284](cache_tuning_20261111/kda_cache.cpp#L261-L284)
1. **每步每线程堆分配 `Scratch`**：进入 `at::parallel_for` 后构造 `Scratch z(chunk, short_only, ...)`（L269），哪怕 `short_only=true`，每个 worker 仍会堆分配并释放 3 个 `std::vector<float>(128)`（`q, k, e`），在 32 核上每 50 µs 争抢一次分配器，本应直接是栈上 `alignas(64) float[128]`；
2. **每步 `at::zeros` 分配并清零输出**（L261）；
3. **未启用 `readout-algebra`**：[kda_cache.cpp:L1095-L1155](cache_tuning_20261111/kda_cache.cpp#L1095-L1155) 早已写好 `kda_cache_decode::decode(..., style=2)`，但线上 `kda_graph_ab_v2.cpp` 调的是 `reference(..., mode=2)`，仍在 `live += delta * k` 之后串行计算第二条 `S · q` 点积与第二次 `_mm512_reduce_add_ps` 水平归约；
4. **单行无展开 + 标量输入/输出转换 + 无预取**：外层 `for (value = 0..127)` 每次只处理 1 行（无 2/4 行展开隐藏水平归约与冷 DRAM 延迟）、无 `_mm_prefetch`、`vp[...]` 标量转 FP32、`op[...]` 标量 `BF(...)` 写回而非 `_mm512_cvtneps_pbh`；
5. **与 `kda_gpu_port_v7::decode` 打平的原因**：[kda_gpu_port_v7.cpp:L448-L470](gpu_graph_cpu_baseline_v7_20261201/kda_gpu_port_v7.cpp#L448-L470) 虽然是粗糙的 `BV=32` `tile` 拷贝 + 4 趟遍历，但在 `B=1` 下产生 `N*H*4 = 128` 个任务跑满 64 核，而 `mode=2` 只用了 32 核且叠加了上述堆分配和标量开销。

### 2.5 缺少合理的 Batch Decode (`B = 1..16`) 与冷缓存测量协议
- 当前 serving 只测了 `B = 1`；尚未测目标纯 Batch Decode 负载 `B = 1, 2, 4, 8, 16`；
- **冷缓存前提**：A3B 每步生成会流式读取 ~6 GB MoE/投影权重，**每次进入 Decode kernel 时 `kda_state` 必然已被洗出 L2/L3、处于冷 DRAM 状态**。独立微基准若不刷新 L3（或在热缓存里反复循环同一 `state`），测出的速度会严重失真。

---

## 3. Decode 定制化设计优化方案

### 3.1 物理前提与公平对照原则
1. **严格区分“工程清理”与“设计收益”**：消除 eager Python/ATen 派发和每步 `malloc` 属于实现卫生，不能冒充架构设计收益。因此在验证中必须先构造一个 **Clean Multi-Stage C++ Baseline（`D-Base1`）**——保留 GPU-flow 的 4 阶段独立 OpenMP barrier 与 `BV=32` 2D Tile-First 核心，但消除多余 `malloc`、重复 `to(kFloat)` 和 `short_conv` 单线程陷阱——以此作为评估以下两项设计优化的**公平基准**。
2. **明确 Intra-Kernel 局部性模型**：不假设 `kda_state` 跨 token 常驻 L2/L3；优化目标是在**单次冷 DRAM kernel 执行内部**消除多阶段全局 barrier、把四阶段中间向量锁死在寄存器/L1、把冷 DRAM 状态访存逼近严格 `1 Read + 1 Write` 下界。
3. **无跨 Request 复杂调度**：负载锁定为 SGLang 默认串行 Prefill + 纯 Batch Decode（`B = 1..16`, 等长 `L = 1`）。当 `B = 2, 4, 8, 16` 时，总 head 数 `B × 32 = 64, 128, 256, 512` 天然是 64 核的精确整数倍，直接静态按 `(n, h)` 映射即可，零负载不均、零跨 request 同步。

---

### 3.2 Design D1：Whole-Head 无栅栏垂直融合（Zero-Barrier Vertical Fusion）

- **设计直觉（GPU vs. CPU 边界差异）**：
  - GPU `fused_recurrent_kda` 为吃满 SM/寄存器，将单个 head 按 `BV=32` 切成 4 个独立 Block，打破了 head 边界，导致沿完整 `D=128` 规约的后置 `gated RMSNorm` 无法零同步融进 core（即便用 CUDA Graph 也仍是多个独立 kernel + 隐式 grid barrier + L2/HBM 中间读写）。
  - CPU 单核拥有 **2 MiB 私有 L2**，轻松容纳整颗 head 的全部状态与工作集（`64 KiB` KDA state + `1.5 KiB` conv state + 栈上向量），因此可保持 **`1 Core = 1 Whole Head`**，使 `short_conv`（depthwise）、`gate/beta`、`KDA core`、`gated RMSNorm` **四段拥有 100% 一致的 `(n, h)` 归属边界**！
- **具体执行结构（单次 OpenMP 并行区，0 内部 barrier）**：
  - 进入并行区前，缓存/复用已预转为 FP32 的层常量参数：`packed_conv_weight`、`conv_bias`、`exp_A_log[H]`、`dt_bias_f32[H, 128]`、`norm_weight_f32[128]`、`norm_bias_f32[128]`（类似现有的 `weight_cache` 按 pointer + version 缓存，零每步重转）。
  - 单次 `#pragma omp parallel num_threads(active_threads)` 内，每个 `(n, h)` 由同一物理核一气呵成跑完 4 步（全栈上 `alignas(64)` 数组，**零堆分配、零中间张量**）：
    1. **Head-Local `short_conv + SiLU`**（仅处理该 head 对应的 `Q` 通道 `[h*128 : (h+1)*128]`、`K` 通道 `[H*128 + h*128 : ...]`、`V` 通道 `[2*H*128 + h*128 : ...]`）：
       - 用 AVX-512 向量化（每次 16 channels，8 次迭代完成 128 channels）读取 `conv_state[slot, c, 0..2]` 与当前 `mixed_qkv[n, c]`，计算 4-tap conv + bias + `SiLU`，同时原地左移更新 `conv_state`；
       - 产出栈上 `q_f32[128], k_f32[128], v_f32[128]`（注意：提供一个编译/运行开关 `preserve_bf16_round`，控制是否在 conv 输出和 core 输出处做一次 BF16 舍入对齐，以便严格验证与原路径逐位/高精度一致）。
    2. **Head-Local `gate / beta` 激活 + `Q/K L2 Norm`**：
       - AVX-512 一次算完 `q_norm[128]`（含 `1/sqrt(D)` 缩放）、`k_norm[128]`；
       - 直接从 BF16 `raw_gate[n, h, 0:128]` 读取，加上 `dt_bias_f32[h]`，按 `lower_bound` 走 normal softplus（`min(x, 20.f)` 防溢出）或 safe sigmoid，直接算完 `alpha[128] = exp(g)` 与 `beta_h = sigmoid(raw_beta[n, h])`。
    3. **1D Row-Streaming 1-Pass KDA 状态更新**（见 3.3 节 D2），直接把 FP32 结果写入栈上 `out_f32[128]`。
    4. **Head-Local `gated RMSNorm` + 向量化写回**：
       - 128 维 `out_f32` 全在本核栈/寄存器里，**零跨核归约**！AVX-512 算 `mean_sq` → `inv_rms = rsqrt(mean_sq + eps)` → 乘 `norm_weight_f32` + 加 `norm_bias_f32` → 乘 `sigmoid(raw_norm_gate[n, h, 0:128])` → 用 8 条 `_mm512_cvtneps_pbh` 一次性写出最终 BF16 `output[n, h*128 : (h+1)*128]`。
  - **活跃核数策略**：
    - `B >= 2`（`B * 32 >= 64`）：`active_threads = 64`（静态均匀切分 `B * 32` 个 Whole-Head 任务）；
    - `B == 1`（`32` 个 head）：默认 `active_threads = 32`（保 Whole-Head 零同步融合，避免 64 核多余唤醒）；另可单独做一组对照实验，对比 `B=1` 下 32 核 Whole-Head 与 64 核 `RV=64`（需在 `gated RMSNorm` 处加 1 次轻量 2 核平方和交换）在冷 DRAM 下的真实延迟谁更低。

---

### 3.3 Design D2：1D Row-Streaming 1-Pass 寄存器常驻 + Readout-Algebra + 多行展开

- **设计直觉（GPU 256 KiB RF vs. CPU 2 KiB ZMM RF）**：
  - GPU Triton `fused_recurrent`（`fla/fused_recurrent.py:L76-L122`）依赖每 SM 256 KiB 寄存器堆，将 `[BV=32, BK=128]`（16 KiB）整块放进寄存器做 2D Tile-First 计算；
  - CPU 单核只有 **32 个 ZMM 寄存器 = 2 KiB**，照搬 2D Tile-First 必然溢出到 L1 并退化为 `state <-> tile` 拷贝 + 4 趟内存遍历。
- **具体微内核设计**：
  1. **1D Row-Streaming（严格 1-Read + 1-Write）**：
     - 将 `alpha[128]`、`kn[128]`、`qn[128]` 保存在栈上 64B 对齐数组（共 1.5 KiB，100% 命中 L1D）；
     - 逐 `v` 行流式读取 `state[v, 0:128]` 进 **8 个 ZMM 寄存器 `live[0..7]`**（512 B），原地完成 decay、点积、rank-1 更新后一次性写回 `state[v, 0:128]`，**零 `tile` 拷贝、零额外遍历**。
  2. **Readout-Algebra（打破两条串行 AVX-512 水平归约关键路径）**：
     - 预计算一次标量 `kq = dot(kn, qn)`（每 head 仅算 1 次）；
     - 在读入 `live[0..7] = state[v] * alpha` 时，**同时并行累加** `pred = dot(live, kn)` 与 `old_out = dot(live, qn)`（总向量指令仍是 `1 mul + 3 FMA`，不减 FLOPs，但把第二次 `_mm512_reduce_add_ps` 彻底移出 `delta` 的关键路径！）；
     - 算出 `delta = (v_f32[v] - pred) * beta_h` 后，第二遍循环只做无归约依赖的 `live += delta * kn; store(state[v], live)`，输出直接 `out_f32[v] = old_out + delta * kq`（1 条标量 FMA）。
  3. **2-Row Unroll + 软件预取（`_mm_prefetch`）**：
     - 每次迭代同时处理 `v` 与 `v+1` 两行（各占 8 个 ZMM，共 16 个 ZMM，仍远低于 32 个 ZMM 上限），重叠两行的冷 DRAM load、FMA 与水平归约延迟，同时对 `state + (v + 2..4) * D` 发射 `_mm_prefetch(..., _MM_HINT_T0)`；
     - 在冷缓存消融中单独对比 `unroll=1` vs `unroll=2` 以及 `style=0 (sequential readout)` vs `style=2 (readout-algebra)`，只保留有实测净收益的组合。

### 3.4 `B = 8..16` 大 Batch 的 NUMA 状态放置检查
- 当 `B = 16` 时，单层 KDA 状态冷读+写达到 **`64 MiB`**，彻底进入 DRAM 带宽受限区间；
- 请在实验环境中检查 `kda_state` pool 的物理页 NUMA 分布（如 `/proc/self/numa_maps` 或对比跨 NUMA 交错分配 `MPOL_INTERLEAVE` / 分域 first-touch 与默认单节点分配），确保 64 核不会挤在单颗 Socket 内存控制器上。

---

## 4. Coding Worker 验证与实验计划

### Step 1：数值正确性验收
- **测试几何**：`B ∈ {1, 2, 4, 8, 16}`，`H=32, D=128`，覆盖 normal gate（`lower_bound=NaN`）与 safe gate（`lower_bound=-5.0`）、非零初始 `conv_state` & `kda_state`、含无效 `slot == -1`、以及连续 32 步 decode 递推；
- **对比基准**：与当前 `kda_graph_ab_v2` 的 decode 路径对照 `output`、`conv_state` 与 `kda_state`：
  - `preserve_bf16_round = true` 模式验证与现路径高精度对齐（及对照 FP64 oracle）；
  - 接入 A3B serving 验证 32/32 生成 token IDs 完全一致。

### Step 2：冷缓存独立算子配对消融（`B = 1, 2, 4, 8, 16`，64 物理核）
> **强制冷缓存协议**：每次计时迭代之间必须通过读写 **> 2×L3（建议 ≥ 512 MiB）的 flush buffer**（或跨足够多独立 state slots 轮转使总 footprint > 2×L3）彻底刷冷 L2/L3，**严禁在热 L2/L3 循环里报 Decode 加速比**！

在相同冷缓存协议与 3 独立进程配对窗口下，对比以下 4 组完整 KDA Decode Operator（从 `mixed_qkv, raw_gate, raw_beta, raw_norm_gate` 到最终 `normed output` 与更新后的 `conv_state / kda_state`）：

| 实验组 | 配置说明 | 目的 |
| :--- | :--- | :--- |
| **`D-Base0`（现状）** | 现行 `kda_graph_ab_v2` decode（`short_conv + gate + core + norm`） | 复现当前线上 ~286 µs/step 基线 |
| **`D-Base1`（公平工程基线）** | 清理完 eager/malloc/单线程陷阱的 **Clean 4-Stage C++ Baseline**（保留 4 阶段独立 OpenMP barrier 与 GPU-flow `BV=32` 2D-tile core） | **论文公平设计对照基线（1.00×）**，严格剥离工程卫生收益 |
| **`D-Cand1`（仅 D2）** | `D-Base1` 中仅将 core 替换为 **D2（1D Row-Streaming 1-Pass + `readout-algebra` / 2-row unroll）** | 隔离 D2 微架构收益（并附 `style=0` vs `style=2`、`unroll=1` vs `2` 消融） |
| **`D-Cand2`（D1 + D2 最终候选）** | **Whole-Head 垂直融合（0 内部 barrier）+ D2**（`B=1` 额外对比 32 核 vs 64 核；`B=8,16` 额外核查 NUMA 放置） | 验证 D1+D2 相对 `D-Base1` 与 `D-Base0` 的真实冷缓存加速比及实测 DRAM 有效带宽（GB/s） |

### Step 3：真实 A3B Serving 端到端验证
- 在 SGLang A3B 串行 Prefill + 纯 Batch Decode（`B = 1, 4, 8, 16`，32 output tokens）下，按 `METRIC_CONTRACT.md` 报告七项正式指标与 `detail_decode` 五阶段细分（含 A/A 偏差检查）：
  - 重点核验 31 步 `B=1` KDA decode operator 从当前的 `~8.88 ms` 压降幅度；
  - 重点核验 `B = 4, 8, 16` 下 KDA decode 在 `decode-KDA-layer` 与 `e2e-decode` 中的真实收益占比。
