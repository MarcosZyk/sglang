# AMX KDA Prefill Head 内并行统一设计方案（方案 B / 方案 C 参数化融合）

本文档面向 `cache_tuning_20261111` 路线（当前 frozen 配置：`kda_cache.cpp` canonical mode 8，`C=32`，`TUNING=447`），给出将 **方案 B（Head 内 $P_v$-Core Cooperative Team）** 与 **方案 C（Macro-Window Shared-Prep + Value-Row Split）** 统一为**一套实现 + 参数化调优**的工程设计，供 coding worker 实现与验证。

> 实现与首轮验证见 [实验报告](../cooperative_head_20261130/REPORT_CN.md)。本方案关于同 L3 配对“必须”且跨域会严重退化的判断未获实测支持；以下内容保留为原始设计假设。
>
> **真实 serving 后验复核（2026-12-01）：** 固定实现的 A→T prefill-kernel 约 1.00×，旧的约 1.4× 是独立 core 的 O→T 结果。T 的 critical worker 可在 barrier 累计等待约 0.7 ms/4K，但同款空 barrier 17 次交接只需约 2.5 µs；主要问题是搭档工作完成时间不均。W16 减少 barrier 次数后仍没有稳定 serving 收益。详见[同步诊断](../head_graph_ablation_20261201/sync_diagnosis_20261201/SYNC_DIAGNOSIS_CN.md)。

---

## 1. 背景与目标

- **现状**：
  - 当前 `kda_cache.reference` / `kda_cache.balanced` 以 `(seq, head)` 为最小并行单元（owner loop 并发度 $N \times H$）。
  - 在 A3B 单请求场景（$B=1, H=32$）跑到 64 核时，有一半物理核空转。
  - **方案 A（零同步纯 $V$ 切分，复制 Step 1）** 在 64 核上仅比 32 核快约 **1.2×**，原因是 $v$-无关的 Step 1（`norm_row` + `kc_incoming_bf16` + `kc_coeff_regs` + `paired_weight`）被完整重复计算，叠加 32→64 核全核 AMX/AVX-512 降频、$B_v=64$ 窄面板折扣以及 owner loop 外部固定开销（[CACHE_MODEL.md](CACHE_MODEL.md) 第 7 节记录长输入外部耗时 7.1–7.9 ms）。
- **核心目标**：
  1. 在**不引入 GPU-dataflow 额外 GEMM / 完整矩阵求逆 / 全序列中间态膨胀**的前提下，消除 Step 1 重复计算，用一套统一内核覆盖 **方案 A（对照） / 方案 B / 方案 C**；
  2. 验证 64 核（及 48/80/96 核）下相对 32 核 `reference (C=32, TUNING=447)` 的真实加速比（区分 **owner loop 纯核内** 与 **完整算子端到端** 两个口径）；
  3. 保持与 canonical mode 8 的数学定义一致（BF16 GEMM operands、FP32 state、activated log-gate、FP32 direct triangular substitution）。

---

## 2. 为什么方案 B 与方案 C 可以统一为一套实现？

观察 KDA Prefill 的 chunk 内数据依赖：

- **Phase A（Step 1，$v$-无关，按 chunk 彼此完全独立）**：
  对任意 chunk $c$（长度 $m \le C$），仅依赖 $Q, K, g, \beta$，产出 5 个只读共享张量（以 $C=32, D=128$ 计，单个 chunk 仅 **~30.5 KiB**）：
  - `rb`（BF16，`2*C*D` = 16 KiB）：incoming decay 加权后的 $[K_\gamma; Q_\gamma]$
  - `coeff_bf16`（BF16，`C*C` = 2 KiB）：下三角 $F$（已转 BF16 供 readout GEMM）
  - `a`（FP32，`C*C` = 4 KiB）：下三角 $A$（供 FP32 三角回代）
  - `wb`（BF16 VNNI，`C*D` = 8 KiB）：reverse decay 加权并 VNNI-packed 的 $\bar{K}$
  - `tail`（FP32，`D` = 0.5 KiB）：chunk 末尾通道衰减系数
- **Phase B（Step 2–5，$v$-相关，按 value 维 $V$ 完全独立、按时间 chunk 顺序递推）**：
  将 $V=128$ 切成 $P_v$ 份，每份宽 $R_V = D / P_v \in \{128, 64, 32\}$，各自私有 `state[v0 : v0+RV, 0:D]`（仅 $64 / P_v$ KiB，常驻私有 L1/L2），按 $c = 0 \dots W-1$ 依次执行：
  1. `pack_state_rows` + `brgemm(2m, RV, D)`（incoming read）
  2. 寄存器常驻三角回代 `kc_solve_rv`（计算 `delta[m, RV]`）
  3. `pack_b(delta)` + `brgemm(m, RV, C)` + **向量化 BF16 输出写回**
  4. `blocked_delta` + `state` decay + `brgemm(RV, D, C)`（outgoing update）

**统一抽象**：方案 B 和方案 C 本质上都是 **“先并行 Prep $W$ 个 chunk（Phase A），同步一次，再沿 $V$ 维并行流式更新这 $W$ 个 chunk 的 state（Phase B）”**，区别仅在于 4 个参数：

| 参数 | 合法取值 | 含义 |
| :--- | :--- | :--- |
| `pv` ($P_v$) | `1, 2, 4`（$R_V = 128 / P_v$） | 单 head 内的 $V$ 维切分数 |
| `window` ($W$) | `1, 2, 4, 8, 16, ...` | 每个窗口包含的 chunk 数 |
| `sync_scope` | `team` / `global` | `team` = 仅同 head 的 $P_v$ 个核局部同步；`global` = 所有 worker 全局 barrier |
| `prep_mode` | `shared` / `replicated` | `shared` = 共享 Phase A；`replicated` = 各核自算 Phase A（无同步，复现方案 A） |

### 参数组合对应的所有执行模式

| 模式 | `pv` | `window` | `sync_scope` | `prep_mode` | 对应方案与适用场景 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline** | `1` | `1` | `team` | `replicated` | 等价于当前 head 级串行 `reference` |
| **方案 A（对照）** | `2` | `1` | `team` | `replicated` | 零同步对照基线（验证 1.2× 复现） |
| **方案 B（紧耦合 Team）** | `2` | `2` | `team` | `shared` | **2-Core Cooperative Team**：每 head 独立双缓冲 122 KiB，无跨 head barrier，$P=64, H=32$ 首选 |
| **方案 B/C 混合（局部大窗）** | `2` | `4` 或 `8` | `team` | `shared` | 同上但进一步摊薄 team 同步，每 head 244–488 KiB 仍在 L2/L3 内 |
| **方案 C（全局大窗）** | `2` 或 `4` | `4, 8, 16` | `global` | `shared` | 全局负载均衡：适用于 $P$ 非 $N \times H$ 整数倍（48/80/96 核）或 ragged batch |

---

## 3. 关键架构细节（必须做对的 5 件事）

> 注：仓库现有 `kda_cache.cpp`（[L1222-L1474](kda_cache.cpp#L1222-L1474)）已有一个早期 `kda_cache_prefill::window_prefill`（方案 C 雏形），但**缺失多项最新微架构优化**，直接对比会明显偏慢。新实现必须修复以下全部问题。

### 3.1 单次 `#pragma omp parallel` + 双缓冲 Team Spin Barrier（消除 fork-join 与多余 barrier）

1. **禁止在窗口循环内反复调用 `at::parallel_for`**：
   - 现有 `window_prefill` 每个窗口调 2 次 `at::parallel_for`（[L1326](kda_cache.cpp#L1326)、[L1408](kda_cache.cpp#L1408)），且每次在 lambda 内部重新构造 `PrepWork`/`RowWork`（反复 heap `std::vector` 分配）。
   - **正确做法**：整个 prefill 只进**一次**并行区（`#pragma omp parallel` 或复用 dedicated `WorkerPool`），每个线程在并行区入口分配一次 `PrepWork`/`RowWork`，退出并行区前只调用一次 `at::native::cpublas::brgemm_release()`。
2. **`sync_scope == team` 采用双缓冲（Ping-Pong `buf[0], buf[1]`），每窗口仅 1 次局部同步**：
   - 对单个 `(n, h)` 的 `P_v` 核小队，分配 2 个窗口槽位 `buf[0]`、`buf[1]`（每槽位存 $W$ 个 chunk，总计 $2 \times W \times 30.5$ KiB；当 $W=2$ 时仅 **122 KiB / head**，32 head 总计 **3.8 MiB**，完全常驻 L3）。
   - 同步数据流证明只需 **1 次 barrier / 窗口**：
     ```cpp
     // 伪代码：team 内每个 member (rank in [0, pv)) 独立执行
     int slot = 0;
     for (int64_t w0 = 0; w0 < n_chunks; w0 += W) {
       int wc = std::min<int>(W, n_chunks - w0);
       // Phase A: team 内按 c % pv == rank 瓜分本窗口的 wc 个 chunk，写入 buf[slot]
       for (int c = rank; c < wc; c += pv) {
         prep_chunk_optimized(buf[slot][c], /*start=*/cp[n] + (w0 + c) * C, ...);
       }
       // 仅需这一次 team-local sense-reversing barrier（_mm_pause 自旋）：
       // 1) 保证本窗口 buf[slot] 已全部写完；
       // 2) 同时保证其他成员已读完上一窗口 buf[slot ^ 1]，下一轮可安全复用 buf[slot ^ 1]！
       team_barrier.wait(pv);

       // Phase B: 各成员只读 buf[slot][0..wc-1]，流式更新私有 state[rank*RV : (rank+1)*RV, :]
       for (int c = 0; c < wc; ++c) {
         update_slice_optimized(buf[slot][c], state_slice, /*v0=*/rank * RV, RV, ...);
       }
       slot ^= 1;
     }
     ```
   - `team_barrier` 必须 `alignas(64)` 按 cache line 对齐，避免相邻 head team 之间的 false sharing。
3. **`sync_scope == global`**：
   - 在同一个 `#pragma omp parallel` 内使用 `#pragma omp barrier` 分隔 Phase A 与 Phase B，同样双缓冲复用预分配 `PrepBuffer`（禁止每窗口 `new`/清零，建议按 `thread_local` 或持久化 workspace buffer 复用，避免 Linux `mmap` 缺页）。

### 3.2 【关键陷阱】同 L3 / 同物理域配对（NUMA / Socket-Aware Team Pairing）

[kda_cache.cpp](kda_cache.cpp#L716-L738) 中的 `interleaved_cpus` 明确注明本机物理域为 **`0..39`, `40..79`, `80..119`**，并且默认将 worker **跨三个物理域交错绑定（interleaved）**。

- **致命错误**：如果在交错绑定的线程池上直接按相邻 thread id `(2k, 2k+1)` 组队，**几乎 100% 的 Head Team 会跨物理域/跨 Socket**，导致每次 30.5 KiB 共享数据与 atomic barrier 全部走跨 Socket 互联（UPI），彻底毁掉方案 B 的 L3 局部性！
- **正确做法**：
  - 在并行区入口用 `sched_getcpu()` 获取每个线程的实际物理 CPU ID，按物理域（`cpu / 40`，或读 `/sys/devices/system/cpu/cpuX/cache/index3/id` L3 域 ID）分组排序；
  - 将**同一物理域/同一 L3 内的核**两两（或每 $P_v$ 个）配成同一个 Head Team（若某物理域核数为奇数，至多 1 个 team 跨域，其余全部同域 L3 命中）。
  - 在验证脚本中打印 `(team_id, rank, tid, physical_cpu, domain_id)` 确认同队同域率。

### 3.3 微内核必须对齐 `TUNING=447`（修复现有 `window_prefill` 的 4 处性能回退）

新实现（包括 `team` 和 `global` 两种模式）的 Phase A / Phase B **必须全部达到甚至超过 `kda_cache_reference::run (C=32, TUNING=447)` 的微内核质量**：

1. **Phase A 必须复用 `kc_incoming_bf16`、`kc_coeff_regs`、`paired_weight`**（[cache_helpers.inc](cache_helpers.inc#L84-L132)）：
   - 替换现有 `window_prefill` [L1366-L1389](kda_cache.cpp#L1366-L1389) 中未寄存器化的 `decay[D]` 循环。
   - `kc_coeff_regs` 写出的 `coeff`（FP32 `C×C`）紧接着用 AVX-512 `_mm512_cvtneps_pbh` 转为 `coeff_bf16` 存入共享槽位；`a` 直接写入共享槽位（无需额外拷贝）。
   - 注意当 $m < C$（尾 chunk）时，`coeff_bf16` 补齐区与 `wb` 尾行补零逻辑须与 `window_prefill` 保持数值一致。
2. **Phase B 必须新增步长为 `RV` 的寄存器常驻三角回代 `kc_solve_rv<RV>`**：
   - 现有 `window_prefill` [L1430-L1444](kda_cache.cpp#L1430-L1444) 既没有寄存器常驻当前行，又用标量循环转换 `vp`。
   - **注意步长差异**：[cache_helpers.inc](cache_helpers.inc#L34-L52) 里现有的 `kc_solve_64` 假设 `delta` 和 `inter` 的行步长是 `D=128` 且外层循环 `value=0..D`；在 $V$-split 模式下，每个 worker 私有的 `z.delta`、`z.inter` 行步长是 **`RV`**（如 `64` 或 `32`），且 `vp` 传入偏移 `vp + start*vs + h*vh + value_start`。请专门实现 `kc_solve_slice_64` / `kc_solve_slice_32` / `kc_solve_slice_128`（均使用 `kc_load_bf16` + 寄存器常驻 `x0..x{RV/16-1}`）。
3. **Phase B 输出写回向量化**：
   - 将现有 [L406](kda_cache.cpp#L406) / [L1450-L1453](kda_cache.cpp#L1450-L1453) 的标量 `op[...] = BF(z.inter[...])` 改为 AVX-512 `_mm512_cvtneps_pbh` 每次写回 16 个 BF16（`RV` 是 16 的倍数）。
   - *公平对比提醒*：为严格隔离“并行切分收益”与“标量写回修复收益”，建议对 `reference` 基线也测一组打开向量化写回的对照数（或单独记录这项增益，遵循 `METRIC_CONTRACT.md`）。
4. **Phase B 状态打包与更新**：
   - 直接复用已有的 `pack_state_rows(z.state_b, state_slice, RV)`（[L1209-L1220](kda_cache.cpp#L1209-L1220)）和 `blocked_delta(z.delta_t, z.delta, m, RV, C, RV)`。
   - 确认 `brgemm(2*m, RV, D, ...)`, `brgemm(m, RV, C, ...)`, `brgemm(RV, D, C, ...)` 的所有 leading dimension 在 `RV=32/64/128` 下均满足 oneDNN/cpublas AMX 对齐要求。

### 3.4 动态派发策略（避免在 $N \times H \ge P$ 时负优化）

当 $N \times H \ge P$（例如并发 $B \ge 2, H=32$ 跑 64 核，或 Kimi-K3 $H=96$）时，head 级并行已经满核，此时开启 $V$ 切分只会有害（增加同步和窄面板损失）。建议的默认自动选择逻辑：
- 若 $N \times H \ge P$：`pv = 1`（退化为 head 级串行 `reference` / `balanced`）；
- 若 $N \times H < P$ 且 $P$ 近似为 $k \cdot (N \times H)$（如 $B=1, H=32, P=64 \Rightarrow k=2$）且请求等长：优先 `sync_scope = team`, `pv = min(4, floor(P / (N*H)))`, `window = 2`（或 `4`）；
- 若 $N \times H < P$ 且存在明显余核（如 $P=48/80/96, H=32$）或 ragged batch：使用 `sync_scope = global`, `pv = 2` 或 `4`, `window = 4..8`。

### 3.5 `PrepBuffer` 零初始化与外部固定开销诊断

- 新算子提供 `reuse_workspace`（线程/全局持久复用的 `PrepBuffer`，避免每次调用 `malloc`/`mmap`/冷页清零）。
- 同时保留 `output_mode`（与 `kda_cache.reference_output` 一致）以便单独剥离 `flow_empty_output`（`at::zeros` 7–8 ms）的影响。

---

## 4. Coding Worker 验证与实验计划

### Step 0：先跑 1 分钟基线诊断（算出理论天花板）
在动工或对比前，先用已有的 `KC_PROFILE` 对 `kda_cache.reference (C=32, TUNING=447)` 与当前方案 A（64 核）在 `B=1, H=32, L=4096 / 6843 / 8192` 上采集一次细粒度 breakdown，记录：
1. **外部固定开销占比** $f_{\text{out}} = (T_{\text{wall}} - T_{\text{owner\_max}}) / T_{\text{wall}}$；
2. **Step 1 占比** $f_1 = (\text{TICK 2} + \text{TICK 3} + \text{TICK 6} + \text{paired\_weight}) / T_{\text{wall}}$；
3. **32 核 → 64 核全核降频系数** $\alpha$（用方案 A 64 核下单个 head 的 Step 1 耗时除以 32 核下单个 head 的 Step 1 耗时）。

据此直接算出理论无损上界 $\text{Speedup}_{\text{upper}} = \frac{1}{f_{\text{out}} + (1 - f_{\text{out}})\cdot \alpha/2}$，用来校准对 1.5× 目标的预期。

### Step 1：数值正确性验收
- **测试几何**：
  - `B=1, H=32, L ∈ {1, 16, 17, 32, 33, 64, 127, 256, 4096, 6843, 8192}`（覆盖短序列、非对齐尾 chunk、跨多窗口）；
  - `B=2/4` 等长与 ragged batch（含 `slot == -1` 无效槽位与 `L == 0` 空序列）；
  - 非零初始 `states`（验证 chunk 0 的 incoming state 读取与衰减正确）。
- **对比基准**：与 `kda_cache.reference (C=32, mode=8, TUNING=447)` 对比 `output` 与最终 `states`：
  - 预期**逐元素几乎完全一致**（`max_abs_err <= 1e-5` 甚至与 `reference` bitwise/ULP 级一致，因数学运算顺序与 BF16 量化点完全一致，仅 GEMM $N$ 维分块不同）。

### Step 2：同进程配对性能扫描（遵循 `CACHE_MODEL.md` 第 8 节协议）
固定 A3B layer0 真实输入分布，在 Docker 绑核环境下，以 **32 核 `reference (C=32, TUNING=447)`** 为 `1.00×` 基线，在 **64 核**（以及可选 48/96 核）下扫描以下参数矩阵：

| 实验组 | 配置 `(pv, window, sync_scope, prep_mode)` | 关注指标 |
| :--- | :--- | :--- |
| G0 (Baseline) | 32 核 `reference (C=32, TUNING=447)` | wall ms / owner-loop ms（基准 1.00×） |
| G1 (方案 A 对照) | 64 核 `(2, 1, team, replicated)` | 验证复现 ~1.2× |
| G2 (方案 B 标准) | 64 核 `(2, 2, team, shared)` | 预期最高局部性、最低同步 |
| G3 (方案 B/C 混合) | 64 核 `(2, 4, team, shared)` & `(2, 8, team, shared)` | 看更大窗口能否进一步摊薄 barrier |
| G4 (方案 C 全局) | 64 核 `(2, 4, global, shared)` & `(2, 8, global, shared)` | 对比 `team` vs `global` 开销差 |
| G5 (去外部开销) | 同 G0/G2，开启预分配/复用输出缓冲（剥离 `at::zeros`） | 看去除 `f_out` 后能否稳定突破 1.5× |
| G6 (跨域负面验证) | G2 关闭物理域配对 vs 开启物理域配对 | 验证同 L3 配对的实际收益 |

### Step 3：报告输出要求
请 coding worker 在验证完成后输出一份简明实验报告（同目录或新实验目录），包含：
1. Step 0 的 `f_out`、`f_1`、$\alpha$ 实测值及理论上限；
2. G0–G6 的 **端到端 wall-time** 与 **owner-loop time** 两套口径加速比（3 次独立进程中位数，附 A/A 控制偏差）；
3. `team_spin` barrier 平均等待时间占比（验证同队两核负载均衡程度）及跨物理域配对统计；
4. 明确结论：在 64 核下是否建议将 `(pv, window, sync_scope)` 纳入 `selected_runtime.py` 的 `N*H < P` 分支。

---

## 5. 历史扩展方案：将前置 `gate_stage` 融进方案 B 的 Phase A（已停止）

> **2026-12-01 后验结论：不采用。** 以下是实验前的设计假设与测试计划，不再是当前实现路线。真实 A3B 4K 中，raw-gate→core 配对边界达到 1.240×，但 prefill-KDA-layer 为 1.029×（进程范围 0.979–1.087×），e2e-prefill 为 1.003×（0.968–1.027×），均无稳定收益；真实 4K 的 output/state normalized RMS 也未达到预设的 <1e-5 阈值。融合代码仅保留在隔离的 opt-in 实验路径，作为负面消融和复现材料。详见[实验报告](../cooperative_head_20261130/fused_gate_20261201/REPORT_CN.md)。

### 5.1 动机（基于首轮实测与 8K Breakdown）

- 首轮验证（[REPORT_CN.md](../cooperative_head_20261130/REPORT_CN.md)）已将 64 核 `recurrent core` 压到 **4K 3.261 ms（1.474×）/ 8K 6.950 ms（1.454×）**（`pv=2, team W8`）。
- 而在真实 A3B 8K（两次 4K）breakdown（[BASELINE_8K_BREAKDOWN_CN.md](../gpu_graph_cpu_baseline_v6_20261130/BASELINE_8K_BREAKDOWN_CN.md)）中，独立的 `gate / β` 阶段耗时约 **2.03 ms**（单次 4K 约 0.7–1.0 ms）。即便 AMX 路线不需要 GPU-flow 的 chunk prefix scan，[kda_unified_v5.cpp](../gate_prealloc_20261128/kda_unified_v5.cpp#L148-L206) 中的 `gate_stage` 仍对整张 **64 MB FP32 `gate[T, H, 128]`**（8K 为 128 MB）做 5–6 趟独立 PyTorch elementwise 读写，随后 KDA core Phase A 又把这 64–128 MB FP32 `gate` 读回 CPU 算 `exp(g)`。
- 相对已经压到 3.26 ms 的新 core，前置 `gate_stage` 占比已放大到约 **20%–30%**。由于 `gate` 与 `beta` 激活完全 **$v$-无关、按 `(token, head)` 独立**，与方案 B 的 Phase A 数据依赖 100% 匹配：
  1. **消灭整张 64–128 MB FP32 `gate` 中间张量**以及 `gate_stage` 的 5–6 趟 DRAM 读写和 OpenMP barrier；
  2. **输入带宽直接减半**：Phase A 直接读 BF16 `raw_gate`（32 MB / 4K），在 AVX-512 ZMM 寄存器内一步算完 `g` → `alpha = exp(g)`，不落盘 FP32 `g`；
  3. **零额外同步、零重复计算**：天然由 `team W8` 的 2 个核按 chunk 对半并行计算（且融合后 Phase A 算力占比略增，方案 B 相对复制准备的方案 A 优势会进一步扩大）。

### 5.2 基于现有 `cooperative_head.inc` 的最小侵入设计

基于 [cooperative_head.inc](../cooperative_head_20261130/cooperative_head.inc) 扩展，**保持原 `kda_cache_team::prefill` 接口与行为不变**，新增隔离入口：

1. **`struct alignas(64) Prepared` 增加 128 字节缓存 `beta`**：
   ```cpp
   struct alignas(64) Prepared {
     BF rb[2*C*D];
     BF coeff[C*C];
     float a[C*C];
     BF wb[C*D];
     alignas(64) float tail[D];
     alignas(64) float beta[C]; // 新增：32 * 4B = 128B，总大小 31,360B（仍 64B 对齐）
   };
   static_assert(sizeof(Prepared) % 64 == 0);
   ```
   - `W8` 双缓冲每 head 仅多占 **2 KiB**（32 head 共多 64 KiB），几乎无容量代价。
   - **零改动复用现有微内核**：`kc_coeff_regs`（Phase A）和 `solve32 / solve64 / kc_solve_128`（Phase B）均按 `beta[int64_t(i)*H + h]` 索引；直接传入 `dst.beta` / `p.beta` 并设 `H = 1, h = 0`，既无需改动任何 solver/coeff 实现，还把原来跨步 `H=32` 读 `bet` 变成了 L1 连续访问。

2. **新增算子入口**：
   - `kda_cache_team::prefill_fused_gate(q, k, v, raw_gate, raw_beta, A_log, dt_bias, states, indices, cu, lower_bound, chunk, pv, window, scope, prep_mode, output_mode, reuse_workspace) -> (Tensor, Tensor(a!))`
   - 配套 observer-only `profile_prefill_fused_gate(...) -> (Tensor, Tensor(a!), Tensor)`（独立编译/入口，避免插桩混入计时）。
   - **输入兼容性**：
     - `raw_gate`：支持 BF16（主路径）与 FP32，形状支持 `[T, H, 128]` 或 `[T, H*128]`（只需 `numel() == T*H*D` 且末维连续，显式读取 stride）；
     - `raw_beta`：支持 BF16 与 FP32，`[T, H]`；
     - `A_log`（`H` 元素，BF16/FP32）与 `dt_bias`（`H*D` 元素，BF16/FP32）：在进入 `#pragma omp parallel` 前一次性预转换为连续 FP32 栈/小数组 `factor[h] = std::exp(float(A_log[h]))`（128 B）和 `bias_f32[H*D]`（16 KiB），开销 < 1 µs，循环内全程驻留 L1。

3. **Phase A 寄存器内融合计算（`norm_row_fused_gate`）**：
   在 `prepare()` 中用 `norm_row_fused_gate` 替换 `norm_row_vecnorm`：
   - **Q/K 归一化**：完全复用现有 `norm_row_vecnorm` 的 AVX-512 路径；
   - **`beta` 激活**：对当前 chunk 的 `i ∈ [0, m)`，计算 `dst.beta[i] = 1.f / (1.f + std::exp(-float(raw_beta[(start+i)*bs + h*bh])))`（可用 AVX-512 向量化算 16 路 sigmoid 或直接标量算 32 个 float，仅占极少周期）；
   - **`gate -> alpha = exp(g)` 一步融合（每行 8 组 16-lane AVX-512）**：
     - 加载 `raw_gate`（BF16 用 `kc_load_bf16`，FP32 用 `_mm512_loadu_ps`）并加上 `bias_f32[h*D + d]` 得 `x`；
     - **分支 A：Normal gate（`std::isnan(lower_bound)`，A3B 默认）**：严格对齐 `at::softplus(x, beta=1, threshold=20)`：
       - `x_clamped = min(x, 20.0f)`（**必须先 clamp 再 `exp`**，防止 `x > 20` 的 lane 触发 `exp` 溢出为 `inf`/`NaN`）；
       - `sp_small = log1p(exp(x_clamped))`（优先使用 PyTorch `at::vec::Vectorized<float>` 的 `.exp()` 与 `.log1p()`，保证小正数不丢精度且全走 AVX-512 SLEEF）；
       - `sp = select(x > 20.0f, x, sp_small)`；
       - `g = -factor[h] * sp`；
       - `alpha = exp(g)`，直接写入 `z.alpha + i*D + d`。
     - **分支 B：Safe gate（`!std::isnan(lower_bound)`，要求 `lower_bound ∈ [-5, 0)`）**：严格对齐 `lower_bound * sigmoid(factor * (raw_gate + dt_bias))`：
       - `u = factor[h] * x`；
       - `sig = 1.0f / (1.0f + exp(-max(u, -88.0f)))`（clamp 防止 `u < -88` 时 `exp(-u)` 溢出为 `inf`）；
       - `g = lower_bound * sig`；
       - `alpha = exp(g)`，直接写入 `z.alpha + i*D + d`。
   - **后续不变**：`z.alpha` 直接喂给 `kc_incoming_bf16`、`kc_coeff_regs(..., dst.beta, m, C, 1, 0)` 与 `paired_weight`。

### 5.3 验证与配对基准测试计划

1. **数值正确性验证**：
   - **对照组**：`gate_stage`（复用 `kda_unified_v5` 精确公式）+ `kda_cache_vecnorm.reference (C32, mode=8, TUNING=447)`，外加独立 FP64 递推 oracle。
   - **测试覆盖**：
     - Normal gate（`lower_bound = NaN`）与 Safe gate（`lower_bound = -5.0`）；
     - `raw_gate` / `raw_beta` 分别测 BF16 与 FP32，包含非连续/view 输入；
     - 几何覆盖 `L ∈ {1, 16, 17, 32, 33, 64, 127, 256, 4096, 6843, 8192}`、B2 ragged、B4 含 `slot == -1` 与空序列、非零续接 state；
     - **极值回归用例**：构造包含 `raw_gate + dt_bias ∈ {-100, -25, -1, 0, +1, +19.99, +20.01, +100}` 的输入，确认 `softplus` 阈值切换与 `sigmoid` 边界无 `NaN/Inf`；
     - 验证 `pv=1`、`pv=2 team W8`、`pv=2 replicated` 三种路径之间 **逐位一致**，且相对未融合参考的 `output` / `states` normalized RMS error 远小于 `1e-5`。

2. **同进程配对性能对比（64 物理核，4K / 6843 / 8K，A3B layer0 真实分布）**：
   计时边界统一为 **“从 `raw_gate / raw_beta / Q / K / V` 到 `core_out / updated state`”**，保持与 [REPORT_CN.md](../cooperative_head_20261130/REPORT_CN.md) 相同的 3 进程随机配对窗口协议（并检查 A/A 控制偏差）：

   | 实验组 | 执行路径 | 目的 |
   | :--- | :--- | :--- |
   | **F0（未融合基线）** | `gate_stage` + `kda_cache_vecnorm.reference (C32, TUNING=447)` | 当前未融合总耗时基线（1.00×） |
   | **F1（未融合 + 方案 B）** | `gate_stage` + `kda_cache_team.prefill (pv=2, team W8)` | 仅开方案 B、未融合 gate 的总耗时 |
   | **F2（融合 + 单 owner）** | `kda_cache_team.prefill_fused_gate (pv=1, W1)` | 隔离纯 `gate_stage` 融合收益 |
   | **F3（融合 + 方案 B）** | `kda_cache_team.prefill_fused_gate (pv=2, team W8)`（及 `W4`） | 当时的主候选（现已停止）：方案 B + gate 融合叠加收益 |
   | **F4（融合 + 方案 A）** | `kda_cache_team.prefill_fused_gate (pv=2, W1, replicated)` | 验证融合后 Phase A 变重，方案 B 相对方案 A 优势进一步扩大 |

   - 同时输出 observer-only profile，核对 `F3` 相对 `F1` 的 `prep_ns` 增量（应远小于省掉的 `gate_stage` wall 时间），并分别报告 `output_mode=0 (zeros)` 与 `output_mode=1 (empty)` 控制组结果。
   - 原计划是在 F3 相对 F0/F1 获得明确净收益且数值达标后接入完整 KDA operator。实际已完成隔离的完整 operator 和 serving A/B；结果未满足数值阈值，整层与 e2e-prefill 无稳定收益，因此停止推进融合路由。

---

## 6. Decode 扩展方案：干净 GPU 3-Kernel 迁移基线与 AMX CPU 定制优化（2026-12-02）

> **目标负载**：A3B (`H=32, D=128`)、64 物理核、SGLang 默认串行 Prefill + 纯 Batch Decode（`B = 1..16`，等长 `L = 1`，不做混批）。
> **核心原则**：**严格区分“实现粗糙 / 非忠实 GPU 移植”与“面向 AMX CPU 的定制化架构设计”**。先构造干净良好实现的 **GPU 3-Kernel CPU 迁移基线（`D-Base`）** 作为官方 `1.00×` 对照，再叠加定制化设计（`D1` / `D2`），既不拿工程清理冒充设计收益，也不把架构设计误归为实现粗糙。

### 6.1 现状剖析与真实 GPU 3-Kernel Decode 参照

在 `../head_graph_ablation_20261201/summary.json`（`detail_decode`，A3B layer 1，`B=1`，**31 步 DECODE 累计**）中，现有 `kda_graph_ab_v2.cpp` decode 路径合计耗掉 **~8.88 ms（~286 µs/step，占完整层 55.95 ms 的 ~15.8%）**：
- `short_conv::decode`：**3.88 ms**（125 µs/step，43.7%）；
- `gated_norm`（`output_norm_stage`）：**1.81 ms**（58 µs/step，20.4%）；
- `recurrence`（`kda_cache_vecnorm mode=2`）：**1.61 ms**（52 µs/step，18.1%）；
- `gate_beta`（`gate_stage`）：**1.47 ms**（47 µs/step，16.6%）；
- `operator_prepare`：0.11 ms（3.5 µs/step）。

对照 SGLang v0.5.23 真实 GPU Decode 参考源码（`kda_triton.py`、`fla/fused_recurrent.py:L213-L267`、`fla/fused_norm_gate.py:L27-L120`），GPU 侧本身是 **3 个干净的 fused Triton kernel**：
1. **GPU Kernel 1 — `causal_conv1d_update`**：单 kernel 融合 4-tap conv + bias + `SiLU` + 原地更新 `conv_state` → 输出 BF16 `conv_out [B, 3*H*D]`；
2. **GPU Kernel 2 — `fused_recurrent_kda_packed_decode`**：单 kernel **已内置融合** `Q/K/V` 切片 + `Q/K L2 norm` + `raw_gate`（softplus/safe sigmoid）与 `raw_beta`（sigmoid）激活 + `BV=32` 2D-tile 状态递推 → 输出 BF16 `core_out [B, H, 128]`；
3. **GPU Kernel 3 — `layer_norm_gated_fwd_kernel`**：单 kernel 融合 FP32 RMSNorm + `weight/bias` + `sigmoid(raw_norm_gate)` → 输出最终 BF16 `output [B, H*128]`。

### 6.2 实现粗糙 / 非忠实移植问题（全部先在 `D-Base` 修干净，不计为设计收益）

1. **`short_conv::decode` 未忠实迁移 GPU Kernel 1**（[direct_short_conv.cpp:L163-L223](../short_conv_20261127/direct_short_conv.cpp#L163-L223)、[kda_graph_ab_v2.cpp:L96-L101](../gpu_graph_ab_v2_20261201/kda_graph_ab_v2.cpp#L96-L101)）：`B <= 3` 时 `grain=B*C+1` 强行单线程；每步 `capture_history` 堆分配 144 KiB 标量拷贝 + 未向量化卷积 + 单线程标量回写 `conv_state` + 尾部额外调 `at::silu_` 与 `.to(BF16)`（多引入 2 道 GPU 不存在的全局 OpenMP barrier）。
2. **`gate_stage (is_decode)` 未忠实迁移 GPU Kernel 2 的内置融合**（[kda_graph_ab_v2.cpp:L162-L174](../gpu_graph_ab_v2_20261201/kda_graph_ab_v2.cpp#L162-L174)）：真实 GPU Decode 没有独立 `gate_stage`；当前 CPU 路径拆成 10+ 个 eager ATen 算子并每步重复算 `dt_bias.to(kFloat)` 与 `A_log.to(kFloat).exp()`。
3. **`output_norm_stage (is_decode)` 未忠实迁移 GPU Kernel 3**（[kda_graph_ab_v2.cpp:L229-L242](../gpu_graph_ab_v2_20261201/kda_graph_ab_v2.cpp#L229-L242)）：拆成 12+ 个 eager 算子（对 `x.to(kFloat)` 调了两遍 `xf`/`xf2`），并每步重转 `weight/bias`。
4. **热路径无意义堆分配与清零**（[kda_cache.cpp:L21, L261, L269](kda_cache.cpp#L261-L269)、[kda_gpu_port_v7.cpp:L452, L474](../gpu_graph_cpu_baseline_v7_20261201/kda_gpu_port_v7.cpp#L448-L475)）：每步每线程在 `parallel_for` 内堆分配 `Scratch` / `tile` 向量（应改为栈上 `alignas(64)` 数组或复用缓冲），每步 `at::zeros` 清零将被完全覆写的输出；基础逐元素运算在 `D-Base` 中也应统一使用干净的 AVX-512 向量化实现。

### 6.3 干净良好实现的 GPU 3-Kernel CPU 迁移基线规格（`D-Base`，官方 `1.00×`）

零每步堆分配、层常量 FP32 预缓存（`packed_conv_weight`、`conv_bias`、`exp_A_log`、`dt_bias_f32`、`norm_weight/bias_f32`）、干净 AVX-512 实现，同时**忠实保留 GPU 的 3-Kernel 结构特征**：
1. **Stage 1（`causal_conv1d_update`）**：1 次 OpenMP 并行区，AVX-512 融合 4-tap conv + bias + `SiLU` + 原地更新 `conv_state` → 写入复用 BF16 `conv_out [B, 3*H*D]`；
2. **Stage 2（`fused_recurrent_kda_packed_decode`）**：1 次 OpenMP 并行区，保留 GPU **`grid = (NV = D/BV = 4, N*H)`（`BV = 32`）**；每个 `(iv, n, h)` task 内置 `Q/K L2 norm` + `raw_gate/raw_beta` 激活，按 GPU **2D Tile-First** 顺序对 `[BV=32, D=128]`（16 KiB）块依次执行 `decay` → `dot(k)` → `rank-1 update` → `dot(q)`（保留更新后再算 `S_new·q` 的顺序）→ 写入复用 BF16 `core_out [B, H, 128]`；
3. **Stage 3（`layer_norm_gated_fwd_kernel`）**：1 次 OpenMP 并行区，按 `B * H` 行单趟 AVX-512 完成 FP32 RMSNorm + `weight/bias` + `sigmoid(raw_norm_gate)` → 向量化写出最终 BF16 `output [B, H*128]`。

### 6.4 面向 AMX CPU 的定制化 Decode 设计（`D-Cand`）

**物理前提**：A3B 每步生成流式读取 ~6 GB MoE/投影权重，每次进入 Decode kernel 时 `kda_state` 必然处于**冷 DRAM 状态**（不假设跨步 L2/L3 常驻，只利用单次 kernel 执行内的 Intra-Kernel 局部性）。纯 Batch Decode `B = 2, 4, 8, 16` 时 `B × 32` 严格为 64 核整数倍，无需跨 request 动态调度。

1. **Design D1 — Whole-Head 无栅栏垂直融合（3 个全局 Barrier → 1 个）**：
   - **硬件根因**：GPU 因 `BV=32` 拆碎 head 边界，无法将沿完整 `D=128` 规约的 `gated RMSNorm` 无同步融进 Kernel 2；CPU 单核 `2 MiB` 私有 L2 轻松容纳整颗 head（`64 KiB` KDA state + `1.5 KiB` conv state + 栈上向量），保持 `1 Core = 1 Whole Head` 时四阶段归属边界 100% 一致。
   - **实现**：全链路压入 **1 次 OpenMP 并行区、0 内部 barrier**；每个 `(n, h)` 在单核栈/L1 内依次完成 Head-Local AVX-512 `short_conv + SiLU` → `Q/K L2 norm + gate/beta`（**仅算 1 遍**，消除 GPU `BV=32` 4× 重复）→ 1D Row-Streaming 状态更新（产出栈上 `out_f32[128]`）→ Head-Local `gated RMSNorm`（**零跨核归约**）+ 8 条 `_mm512_cvtneps_pbh` 直接写出最终 BF16 `output`（附 `preserve_bf16_round` 开关核验中间 BF16 量化点对齐）。
   - **活跃核数**：`B >= 2` 满 64 核静态分派；`B = 1` 默认 32 核保 Whole-Head 无同步融合（另配对测 `B=1` 下 64 核 `RV=64` + 轻量 2 核平方和交换对比冷 DRAM 延迟）。
2. **Design D2 — 1D Row-Streaming 1-Pass 寄存器常驻 + Readout-Algebra + 2-Row 展开/预取**：
   - **硬件根因**：GPU 单 SM 寄存器堆 256 KiB（装得下 16 KiB 2D tile），x86 CPU 单核仅 **32 个 ZMM = 2 KiB**（差 128×），照搬 2D Tile-First 必然溢出到 L1 退化为多趟遍历；且 AVX-512 水平归约 `_mm512_reduce_add_ps` 延迟高。
   - **实现**：
     - 反转为逐 `v` 行 **1D Row-Streaming**：单行 512 B 常驻 **8 个 ZMM `live[0..7]`**，从冷 DRAM 严格 **1-Read → 原地更新 → 1-Write**；
     - **`readout-algebra`**：预计算 `kq = dot(kn, qn)`，在第一遍 `live = state[v] * alpha` 时并行累加 `pred = dot(live, kn)` 与 `old_out = dot(live, qn)`（总指令仍为 `1 mul + 3 FMA`，把第二次水平归约移出 `delta` 关键路径），随后仅做无归约依赖的 `live += delta * kn; store` 与 `out[v] = old_out + delta * kq`；
     - **2-Row Unroll + `_mm_prefetch`**：同时推进两行（16 ZMM）隐藏冷 DRAM 访存与归约延迟（单独消融 `style=0` vs `2`、`unroll=1` vs `2` 验证冷 DRAM 净收益）。
3. **`B = 8..16` NUMA 放置核查**：`B = 16` 单层冷状态读写达 `64 MiB`，核查 `kda_state` pool 跨多物理域/NUMA 分布，避免单 Socket 内存控制器拥塞。

### 6.5 Decode 验证与冷缓存配对实验计划

1. **正确性验收**：覆盖 `B ∈ {1, 2, 4, 8, 16}`、normal/safe gate、非零初始 `conv_state / kda_state`、`slot == -1`、连续 32 步 decode 递推，核对 `D-Base` / `D-Cand1` / `D-Cand2`（含 `preserve_bf16_round`）与现路径及 FP64 oracle 一致性，以及 A3B 32/32 输出 token IDs 一致。
2. **冷缓存独立算子配对消融（`B = 1, 2, 4, 8, 16`，64 物理核）**：
   - **强制冷缓存协议**：每次计时迭代前必须用 **> 2×L3（建议 ≥ 512 MiB）的 flush buffer** 刷冷 L2/L3（或跨总 footprint > 2×L3 的多组 state slots 轮转），**严禁在热 L2/L3 循环里报 Decode 加速比**。
   - 统一完整 KDA Decode Operator 计时边界，3 独立进程配对对比：
     - **`D-Legacy`**：现行 `kda_graph_ab_v2` decode（仅作历史诊断参考，不作设计加速比分母）；
     - **`D-Base`（官方 `1.00×` 基线）**：干净良好实现的 GPU 3-Kernel CPU 迁移版；
     - **`D-Cand1`（`D-Base` + D2）**：保留 3 Stage，仅 Stage 2 换为 D2（隔离寄存器堆微架构收益，附 `style=0/2`、`unroll=1/2` 消融）；
     - **`D-Cand2`（D1 + D2）**：Whole-Head 垂直融合 + D2（`B=1` 附 32 核 vs 64 核；`B=8,16` 附 NUMA 对照；报告实测有效 DRAM 带宽 GB/s）。
3. **真实 A3B Serving 验证（`B = 1, 4, 8, 16`，串行 Prefill + 纯 Batch Decode，32 output tokens）**：按 `METRIC_CONTRACT.md` 汇报 `D-Base` vs `D-Cand2` 的七项正式指标、`detail_decode` 细分耗时与 A/A 偏差（目标 ≤ 5%）。
