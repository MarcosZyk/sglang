# Section 3（AMX CPU Inversion）实测性能数据需求清单

本文档梳理论文 Section 3（`03_inefficiency_analysis.tex`：*Rethinking GPU KDA Kernels on CPUs*）中 **AMX CPU inversion** 论证所需的全部实测性能数据，供 coding / 实验同学在最新干净代码（统一 `FTZ/DAZ`、V7 `G` 与最新 `N/A/V`）上采集最新数据。

**核心原则**：
- **排除 Section 5 已覆盖的数据**：不重复跑 §5 主表、消融、核数扫描或 Appendix C decode 实验。
- **遵循最小化与干净口径**：严格遵守 [EXPERIMENT_STANDARD_CN.md](EXPERIMENT_STANDARD_CN.md) 与 [METRIC_CONTRACT.md](METRIC_CONTRACT.md)（Docker、P64/interleaved、SMT 兄弟预留、统一 64-worker `FTZ/DAZ 0x8040`、零主计时扩容、不覆盖既有生产 `.so`）。
- **替换历史过期口径**：此前旧版稿件在 §3.1/§3.2 中曾引用旧 V6 基线（8K `27.25 ms`）的内部阶段拆分，现已因基线更新为干净 V7（8K `~22.5 ms`）而移除；本文档旨在用最新干净代码补齐 §3.1（Compute Tax）与 §3.2（Memory Tax）的直接实证。

**2026-12-24 实测补充**：[最新结果与论文使用范围](results/section3_inversion_20261224/REPORT_CN.md)已完成。8K G=22.431 ms，计算税归因占12.60%、Stage1时间倍率1.303×；理论FLOPs倍率不能当作实测时间倍率。G Work与本清单预期精确一致，但当前A/V scratch实测392/344 KiB/worker，应替换下文旧456/376.5数字；2K Work已超过128 MiB聚合L2。容器PMU被EPERM拒绝，按下文降级方案交付；未测DDR5流量、未观察明显缓存阈值跳变，不把Scan+Out全部算作纯内存税。STREAM-style逻辑带宽590.88 GB/s，8K常规矩阵/求解FLOPs占比精确2.4994%。原清单保留原始需求，具体测量定义及全部原始样本以结果报告为准。

---

## 一、已由 Section 5 / Appendix 覆盖的数据（无需重测，直接复用）

以下 §3 中引用的性能数字均已存在于最新干净结果中，**本次不要重跑**：

| §3 位置 | 指标内容 | 最新实测值 | 已有数据源 |
|---|---|---|---|
| §3 导言 | 20 层 KDA operator / C++ kernel 占基线 `G` model 时间比例（1K–32K） | `22.7%–28.2%`（operator）/ `14.8%–18.9%`（C++ kernel） | `results/prefill_paper_20261222/components.csv`、`results/prefill_llama_uniform_20261223/component_shares.json` |
| §3 导言 | Decode C++ KDA 占比与收益（已移至 Appendix C） | `2.26%–2.85%` layer 占比，`1.002–1.012×` layer、`1.17–1.59×` kernel | `results/decode_layer64_20261208`、`results/decode_cold_topology_20261208` |
| §3.1 | 8K 基线 `G` kernel 延迟及 1K/8K/32K 占代表层比例 | `22.48 / 22.53 ms`；layer 占比 `19.1% (1K) → 27.0% (8K) → 30.4% (32K)` | `results/prefill_paper_20261222/main.csv`、`components.csv` |
| §3.1 | 64 核 GPU-flow (`G`) → 32 核 head-owned (`N`) 净反转加速 | `1.29–1.36×`（1K–32K 全正） | `results/prefill_paper_20261222/ablation.csv` |
| §3.1 | `G` 从 32 核扩到 64 核的实际并发收益（佐证 Eq. 5 中 $S_{\text{occ}} \approx 2\times$） | 16K：`89.46 → 46.54 ms`（`1.92×`） | `results/prefill_paper_20261222/core_scaling.csv` |

---

## 二、Section 3 新增实测需求清单（按优先级排序）

### 【P0 · 必测】S3-1：干净版 V7 GPU-flow（`G`）的内部 Stage Breakdown

**服务论文论点**：
- **§3.1（Compute Tax）**：量化 GPU 块间并行引入的**纯额外计算税**（$\mathbf{A}^{-1}$ 矩阵求逆 + $\mathbf{U}, \mathbf{Z}$ 重算）在 `G` kernel 总时间与 Stage 1 中的实测耗时与占比，直接支撑 Eq. (4)–(5) 的 $2.1\text{--}3.1\times$ 理论计算税模型。
- **§3.2（Memory Tax）**：量化三阶段全局解耦后 **Stage 2（Scan）** 与 **Stage 3（Out）** 的实测耗时与占比，并观察各阶段每 token 延迟（$\mu\text{s/token}$）随序列长度跨过 L2（`128 MiB`）与 L3（`504 MiB`）的变化。

**实验配置**：
- 硬件与环境：64 物理核（`interleaved`）、`B=1, H=32, D=128, C=64`、统一 64-worker `FTZ/DAZ (0x8040)`、复用已捕获的真实 KDA 首层输入（同输入回放或单次 serving 均可；优先与 `prefill_paper_20261222` 同口径的 `prepared_prefix=true` 路径）。
- 序列长度：
  - **必测主点**：`L = 8192`（§3 主剖析点，对应 $V_{\text{mat}} = 592\,\text{MiB} > 504\,\text{MiB}$ L3）。
  - **强烈建议同轮顺手覆盖**：`L ∈ {1024, 4096, 8192, 16384, 32768}`（覆盖 $V_{\text{mat}} < \text{L2}$、$\text{L2} < V_{\text{mat}} < \text{L3}$、$V_{\text{mat}} > \text{L3}$ 全区间；只测 `G` 单端点，整轮仅需数十秒）。

**计时切分要求（对照 `native/gpu_baseline.cpp` 的 `mark(0..7)`，务必拆开两处混合区间）**：

`native/gpu_baseline.cpp` 现有 `profiling=true` 已内置 `times[0..7]`，但 `mark(4)` 和 `mark(5)` 混合了“有用准备 $E_{\text{par}}$”与“纯计算税 $\Delta E_{\text{inv}}$”，**必须细分**如下：

| 阶段编号 | 对应 `gpu_baseline.cpp` 代码区间 | 归属类别 | 说明 |
|---|---|---|---|
| `s0_l2norm_q` | `mark(0)`（L216–223） | Stage 1 有用准备（$E_{\text{par}}$） | `Q` 的 $L_2$ norm + 写 `w.qn` |
| `s1_l2norm_k` | `mark(1)`（L224–231） | Stage 1 有用准备（$E_{\text{par}}$） | `K` 的 $L_2$ norm + 写 `w.kn` |
| `s2_prefix_ext` | 上游 `graph.cpp::gate_stage`（L242–261） | **核心外**（仅 `G` 执行） | serving 中 `prepared_prefix=true`，需单独测 `gate_stage` 开启 vs 关闭 `make_prefix` 的差值，**单独列出、不并入 `G` core 总耗时** |
| `s3_stage1_diag` | `mark(3)`（L311–319） | Stage 1 有用准备（$E_{\text{par}}$） | 对角 `16×16` 块 $\mathbf{A}, \mathbf{A}_{\text{qk}}$ 计算 + 写 `w.diag, w.F` |
| `s4a_inter_gram` | `mark(4)` 前半（L354–385） | Stage 1 有用准备（$E_{\text{par}}$） | **⚠️ 需从 `mark(4)` 拆出**：非对角 `16×16` 块 $\mathbf{A}, \mathbf{A}_{\text{qk}}$ 构造 |
| `s4b_matrix_inv` | `mark(4)` 后半（L388–405） | **纯 GPU 计算税（$\Delta E_{\text{inv}}$）** | **⚠️ 需从 `mark(4)` 拆出**：`16×16` 对角块求逆 + `64×64` 分块求逆合并 + 写 `w.inv` |
| `s5a_recompute_UZ` | `mark(5)` 内 `recompute` 前半（L326–344） | **纯 GPU 计算税（$\Delta E_{\text{inv}}$）** | **⚠️ 需从 `mark(5)` 拆出**：$\mathbf{U}=\mathbf{A}^{-1}(\mathbf{D}_\beta\mathbf{V}_c)$、$\mathbf{Z}=\mathbf{A}^{-1}(\mathbf{D}_\beta\bar{\mathbf{K}})$ 矩阵乘及 BF16 写回 |
| `s5b_recompute_Kend` | `mark(5)` 内 `recompute` 后半（L345–349） | Stage 1 有用准备（$E_{\text{par}}$） | **⚠️ 需从 `mark(5)` 拆出**：$\mathbf{W} = \mathbf{K}_{\text{end}}$ 计算与写回 |
| `s6_stage2_scan` | `mark(6)`（L414–439） | **Stage 2（Scan + Snap）** | 跨 chunk 串行状态扫描：写 `w.snap`、打包 `S^T`、`Z S^T`、写 `w.delta`、状态衰减与更新 |
| `s7_stage3_out` | `mark(7)`（L440–459） | **Stage 3（Out + Reload）** | 独立输出计算：重读 `w.snap, w.F, w.delta, w.qn`，打包 `Q_g, S^T`，输出 GEMM 并写回 `out` |

**防失真与验收要求**：
1. **不修改既有生产 `.so`**：所有诊断插桩放到独立诊断构建目录（如 `build/native/section3_diag/`）。
2. **禁止拆 barrier 扭曲原总耗时**：`s4a/s4b` 和 `s5a/s5b` 在原实现中处于同一个 `at::parallel_for` 内部，建议在 worker 内用轻量时钟累计各子段 CPU time 占比，再乘以该 `parallel_for` 实测 wall-time 进行归因（同时可附带“拆出独立 barrier 的 wall-time 校验”，但主表必须以不增加额外 barrier 的原图为准）。
3. **总耗时一致性核验**：插桩版总和（`s0+s1+s3+s4+s5+s6+s7`，含 `output.zero_()`）必须与同输入未插桩 `kda_paper_gpu_v7::run_out` 的中位数偏差 **`<3%`**，且输出与最终 state 与原版**逐位一致**。
4. **必须直接导出的聚合指标**：
   - `compute_tax_ms = s4b_matrix_inv + s5a_recompute_UZ` 及占 `total_G_kernel` 的百分比；
   - `useful_stage1_ms = s0 + s1 + s3 + s4a_inter_gram + s5b_recompute_Kend` 及实测 `(useful_stage1_ms + compute_tax_ms) / useful_stage1_ms`（对照 Eq. 4–5 理论 `2.1–3.1×`）；
   - `stage2_plus_stage3_ms = s6_stage2_scan + s7_stage3_out` 及占 `total_G_kernel` 的百分比；
   - 各长度的每 token 阶段耗时（`µs/token`）。

---

### 【P0 · 必核验】S3-2：实测 `V_mat` 物化缓冲区字节清单（对齐 §3.2 数值）

**服务论文论点**：§3.2 Eq. (6) 声称 `G` 的序列线性中间缓冲 $V_{\text{mat}}$ 在 4K/8K/32K 达到 `296 MiB / 592 MiB / 2.31 GiB`（超过 `128 MiB` 聚合 L2 和 `504 MiB` 聚合 L3），而 head-owned 方案为 $O(1)$ 每核本地 scratch。

**需求**：
- 在 `L ∈ {1024, 2048, 4096, 8192, 16384, 32768}` 下导出运行期实际分配字节清单（核对 `kda_paper_gpu_v7::initialized_bytes()` 与 `Work::size()` 逐张量字节明细）：
  - `Work` 内部缓冲（`qn, kn, U, Z, Kend, delta, F, inv, diag, snap`）：理论精确值为 `74 / 148 / 296 / 592 / 1184 / 2368 MiB`（其中 `snap` 占 `16 / 32 / 64 / 128 / 256 / 512 MiB`、`inv` 占 `4 / 8 / 16 / 32 / 64 / 128 MiB`）；
  - 明确区分并单列上游 `gate_stage` 传入的 FP32 `prefix` 字节数（`16 / 32 / 64 / 128 / 256 / 512 MiB`），避免与 `Work` 内部统计混淆；
  - 同表列出 `N`、`A`（`456 KiB/core × 32`）、`V`（`376.5 KiB/core × 64`）的实际持久化 scratch 字节数，以实测数据锚定 $O(L)$ vs $O(1)$ 对比。

---

### 【P1 · 强烈建议】S3-3：L2/L3 溢出与 DDR5 实际流量硬件实证（`G` vs `N` vs `V`）

**服务论文论点**：§3.2 目前仅从 $V_{\text{mat}}$ 大小与峰值带宽推算“越过 L2（4K）和 L3（8K）后产生 $\ge 1.5\,\text{ms}$ 的 DDR5 流量”。如果能拿到直接硬件 PMU 计数器证据，§3.2 的内存税论证将从“分析推算”升级为“硬件实测铁证”。

**实验配置**：
- 对比端点：**`G`（GPU-flow, `C=64`）vs `N`（Head-owned chunk-serial, `C=64`）vs `V`（AMX-native, `C=32, W=8, Pv=2`）**。
  - *重点看 `G` vs `N`*：两者同为 `C=64`、未做微内核融合，差异纯粹来自“三阶段全局缓冲 vs 私有 L2 串行数据流”。
- 序列长度：`L ∈ {1024, 4096, 8192, 16384}`（跨过 `128 MiB` L2 与 `504 MiB` L3 两个硬件阈值），`P=64, B=1`，统一 `FTZ/DAZ`。

**优先采集指标（若宿主机/容器具备 `perf` PMU 权限）**：
1. 核内缓存事件（按 64 个绑定计算核聚合）：`L2 misses` / `LLC-loads` / `LLC-load-misses`（及每 token 的 LLC miss 数）。
2. Uncore IMC 内存控制器事件（若宿主可见 `uncore_imc_*/cas_count_read` + `cas_count_write`）：
   - 单次 kernel 调用的**实测 DDR5 读字节、写字节、总流量（MiB/layer）**（可在稳态下连续重复调用固定次如 $R$ 次以摊薄窗口边界，同时明确记录 $R$ 以及每次是否共享同一份固定输入，并换算为单次 MiB/layer 与 KB/token）；
   - 对比实测 DDR5 流量与 §3.2 理论 $2 V_{\text{mat}}$，以及 `G` 相对 `N`/`V` 的实际 DRAM 流量放大倍数。

**降级方案（若容器/宿主无 PMU/IMC 权限）**：
- 如实记录权限受限情况（不虚构 DRAM 流量数字），以 **S3-1 中 `G` 与 `N` 在 `1K/4K/8K/16K/32K` 的 `µs/token` 扩展斜率对比**（特别是 Stage 2/3 在跨越 4K/8K 时的每 token 耗时抬升）作为替代实证。

---

### 【P2 · 可选加分，总耗时 < 1 分钟】S3-4：单机持续 DDR5 带宽 & `2.5%` FLOPs 占比核验

1. **64 核持续 DDR5 带宽实测（STREAM Copy / Triad，约 10 秒）**：
   - §2.2 表 1 与 §3.2 目前引用的是 `825 GB/s` 理论峰值带宽（推算 $T_{\text{stage}} \ge 1.5\,\text{ms}$）。在相同 64 物理核绑核（`interleaved`、大数组远超 `504 MiB` L3）下跑一次 STREAM Triad / Read-Write，给出本机**实测持续 DDR5 带宽**，可将 §3.2 的 DDR5 staging 时间下界锚定到真实机器带宽。
2. **8K 理论 FLOPs 占比（`2.5%`）可复现核验脚本（零性能采样）**：
   - Intro 与 §3.1 均写了“8K 下 KDA core 占 `27.0%` layer 时间，但仅占 **`2.5%`** 理论 layer FLOPs”。请基于模型 `config.json`（`Kimi-Linear-48B-A3B-Instruct`）写一个简短算术校验脚本，输出 8K（以及 1K/32K）下 KDA recurrence 理论 FLOPs 与完整 KDA decoder layer（含 QKV/O/gate 投影 + active MoE FFN + shared expert + KDA）理论 FLOPs 的精确比值，确保该 `2.5%` 无任何算术误差。

---

## 三、交付物格式建议

建议将结果统一归档至 `research/kda_system/results/section3_inversion_20261224/`（或实际执行日期）：

- `REPORT_CN.md`：包含可直接填入论文 §3.1 / §3.2 的核心汇总表（8K stage breakdown、`E_par` vs `ΔE_inv`、Stage 2+3 占比、`V_mat` 字节表、PMU/DRAM 流量或降级曲线、持续 DDR5 带宽与 FLOPs 核验）。
- `stage_breakdown.csv` / `stage_breakdown.json`：S3-1 各长度完整 3 轮 A/C/A 或重复采样的逐阶段原始时钟、中位数与插桩开销核验。
- `vmat_audit.json`：S3-2 逐张量运行期字节核验（`G` vs `N/A/V`）。
- `pmu_memory.csv` / `pmu_memory.json`：S3-3 硬件缓存与 DDR5 流量实测（若不可用则记录 `pmu_available: false` 与原因）。
- `stream_bandwidth.json` & `flops_audit.json`：S3-4 实测持续带宽与 FLOPs 占比核验。
- `provenance.json` & `isolation_restored.json`：按既有标准保留源码/二进制 SHA256、64-worker `FTZ/DAZ` 与绑核审计、环境恢复回执。
