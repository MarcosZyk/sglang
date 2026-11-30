# AMX KDA Prefill Head 内并行统一设计方案（方案 B / 方案 C 参数化融合）

本文档面向 `cache_tuning_20261111` 路线（当前 frozen 配置：`kda_cache.cpp` canonical mode 8，`C=32`，`TUNING=447`），给出将 **方案 B（Head 内 $P_v$-Core Cooperative Team）** 与 **方案 C（Macro-Window Shared-Prep + Value-Row Split）** 统一为**一套实现 + 参数化调优**的工程设计，供 coding worker 实现与验证。

> 实现与首轮验证见 [实验报告](../cooperative_head_20261130/REPORT_CN.md)。本方案关于同 L3 配对“必须”且跨域会严重退化的判断未获实测支持；以下内容保留为原始设计假设。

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
