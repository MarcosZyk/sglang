# KDA on AMX CPU 论文全量实验数据需求与 Conduction 修复清单

- **适用论文版本**：`amx-inflation/KDA/paper/`（`00_abstract.tex`、`01_introduction.tex`、`02_background_and_model.tex`、`03_inefficiency_analysis.tex` [§3]、`03_design.tex` [§4]、`04_evaluation.tex` [§5]、`06_conclusion.tex`；`99_appendix.tex` 仅含算法推导与微内核实现细节，**无需补充任何 Appendix 实验**）
- **对应实验代码分支**：`marcoszyk/research/amx-kda-graph-ab-20261130`（基准提交 `28aab5b196`）；参考探索分支 `marcoszyk/research/amx-kda-adaptive-core-20261204`（`c4e4244ebc`）
- **文档目的**：从当前论文框架中完整抽取 **§3、§5（及 §1/§4/§6 对应引用）所需的全部实验数据项**，并将此前审计出的已有实验（`prefill_paper_20261203`、`decode_paper_20261203`、`core_scaling_20261204`、`gpu_graph_cpu_baseline_v6_20261130`、`adaptive_core_20261204`）中的 **Conduction 漏洞与修复规范** 一一绑定，供实验侧逐项修补、产出可直接入稿的干净数据。

---

## 一、论文全章节实验数据总览（Paper-to-Experiment Matrix）

| 实验包 | 对应论文章节与图表 | 论文需要的核心数据项 | 当前已有数据的核心漏洞 | 优先级 |
|---|---|---|---|---|
| **EXP-1** | §1 L10, §3.1 L58, §3.2 L79/L88 | 8K 单请求 unchunked Prefill 下 **V7 GPU-flow baseline** 的 Layer 1 分解、Recurrent Core 细分阶段耗时、$V_{\text{mat}}$ 字节核算、理论 FLOPs 占比 | 旧数据来自 **V6 chunked (2×4K)** 而非 §5 的 **V7 unchunked 8K**；且 `4.12 ms` 实为 `inter 系数 + full inverse` 合计，被误标为纯 `matrix inversion` | **P0** |
| **EXP-2** | §1, §5.2 (`fig:prefill-speedup`), §6 | 64 核 `B=1`, `L∈{1K,2K,4K,8K,16K,32K}` Prefill `G → Final` 的 4 层次时延（Kernel / Layer 1 / Model / TTFT）及 20 层 KDA operator 占比 | **19/24 单元未通过 `max A/A ≤ 5%`**（4K kernel 高达 `32.2%`，16K `24.8%`）；`OMP_WAIT_POLICY=unset` | **P0** |
| **EXP-3** | §4.2, §5.3 (`fig:prefill-ablation`) | 64 核 `B=1`, `L∈{1K..32K}` 机制消融：`G→S2 (+Chunk-Serial)`、`S2→Final (+Value-Split)`，以及 `G→S64`、`S64→S1`、`S1→S2`、`S3 vs shared_team` | ① **缺少直接配对 `G→S2`**（论文引用了未直接配对数字）；② **Private (`S3`) vs Shared (`policy=4`) 存在直接矛盾**（§5.3 称 private 赢 `1.09×`，但 `adaptive_core` 中 shared 赢 `S3` 达 `1.288×`）；③ 子消融 A/A 噪声高达 `119.3%` | **P0** |
| **EXP-4** | §1 L10, §3.3 L117, §5.4 (`fig:decode-speedup`) | 64 核 `B∈{1,2,4,8,16}` 纯 Decode `Base → FuseRow1`（完整 KDA decode 算子、Layer 1、占比）+ 冷缓存 `ACTIVE/PASSIVE`、`B=1 Team64`、L1 内循环诊断 | ① **`[SOURCE]*B` 致命漏洞**：B 个完全相同 prompt + `temperature=0` 导致 MoE 专家塌缩、`layer ms` 人为偏低、KDA 占比虚高；② `B=4 > B=8` 层耗时倒挂；③ **10/10 单元 A/A 失败**（`14.3%–23.0%`）；④ `OMP_WAIT_POLICY=unset` | **P0** |
| **EXP-5** | §5.5 (`fig:core-scaling`) | `P∈{32,48,64,80}` 核扩展：(a) 16K Prefill KDA kernel (+ Layer/Model)，(b) Decode 完整算子 (+ Layer) | ① Prefill 32 核硬跑静态 `S3 (pv=2)` 造成 **1.58× 人为劣化**（`34.98 ms` vs `pv=1` 的 `23.18 ms`），虚抬 `32→64` 扩展比；② Decode 仅测 `B=1`（32 任务），48–80 核全负扩展；③ **17/20 单元 A/A 失败**（最高 `29.0%`）；④ 拓扑核分布漂移 | **P0** |

---

## 二、全局 Conduction 共性问题与强制修复规范（所有实验必改）

在重跑任何正式实验之前，必须先统一以下 5 条底线规范，否则所有结果仍只能标为“诊断性数据”而无法正式入论文。

### 1. [P0] 彻底治理 A/A 噪声（当前 46/54 主单元未过 5% 门槛）
- **现状问题**：
  - `prefill_paper_20261203` 主表 **19/24** 失败（kernel max A/A `9.6%–32.2%`；`S64→S1` 1K 达 `119.3%`）；
  - `decode_paper_20261203` **10/10** 全军覆没（kernel max A/A `14.3%–23.0%`、layer `8.9%–14.0%`）；
  - `core_scaling_20261204` **17/20** 失败（prefill 32 核 `26.4%`、decode 80 核 `29.0%`）。
- **根因定位**：
  1. 共享宿主机未隔离其他后台进程（`pipeline lock` 仅互斥本组任务，未排除同机其他进程争抢 LLC/DDR5 带宽或 CPU 核）；
  2. `OMP_WAIT_POLICY` 保持 `unset`（runtime default 导致空闲线程休眠唤醒抖动，对 `70–200 µs` 的 decode 和 `1–10 ms` 的短 prefill 杀伤极大）；
  3. 每组 `A/C/A` 仅跑 1 次请求、每加载仅 3 组，偶发 OS/后台抖动直接拉爆 `max A/A`。
- **强制修复措施**：
  1. **宿主机静默验证**：正式实验前与每加载前后记录 `uptime` / 非测试核 CPU 利用率（`mpstat`），确保无其他高内存/高 CPU 后台负载；在 `publication_check.json` 中记录背景负载摘要。
  2. **OpenMP 环境变量显式锁定**：所有正式主实验显式固定：
     - `OMP_NUM_THREADS=P`、`OMP_THREAD_LIMIT=P`
     - `OMP_PROC_BIND=true`、`OMP_PLACES`（唯一物理核列表，按跨物理域轮询均衡选取，见下条）
     - **`OMP_WAIT_POLICY=ACTIVE`**（Decode 若需展示屏障等待策略敏感性，在冷缓存/专项对照中显式加测 `PASSIVE`，主实验不允许 `unset`）。
  3. **采样稳健性升级**：每加载从 `3 组 A/C/A × 每臂 1 次` 升级为 **`5 组 A/C/A × 每臂连续 3–5 次取臂内中位数`**（参考 `adaptive_core_20261204` 的做法，该协议已将完整 KDA 算子 max A/A 压至 `3.4% / 4.7%`）。仍然保留所有原始样本，**禁止人工剔除慢样本**。
  4. **A/A 噪声记录与门禁放宽（2026-12-07 更新）**：`paper_clean_20261207` (`b494a92d1a`) 已证实全部工程与协议修复生效（Decode `max A/A` 已降至 `1.6%–4.6%`，8K Prefill `layer/model/TTFT` 已降至 `1.8%–2.9%`），偶发 `~10%` 单对尖峰源于宿主机容器外在线 SMT 兄弟线程。因此，**取消 `max A/A ≤ 5%` 的一票否决自动中断门禁**——保留全部去噪配置（`ACTIVE` + 均衡绑核 + 辅助线程隔离 + 臂内多次采样中位数）并如实输出 `median_aa_pct`、`max_aa_pct`、`passed_pairs / total_pairs` 与 `3-load min–max`（绝不丢弃慢样本），只要主趋势与 `median A/A` 稳健即可直接完成 EXP-1 ~ EXP-5 全量数据采集。

### 2. [P0] 禁止任何跨对照乘法拼接或非配对中位数相除
- **现状问题**：`04_evaluation.tex` §5.3（`fig:prefill-ablation`）正文报告 `+Chunk-Serial`（即 `S2: C32/pv1/W8`）相对 `Baseline (G)` 为 `2.13–2.50×`（16K `53.88 → 22.33 ms`），但 `prefill_paper_20261203` 从未跑过直接配对 `G → S2`。
- **强制规范**：凡论文图、表、正文直接对比的任意两个 arm `(A, C)`，**必须存在同进程直接配对的 `A/C/A` 实测**；计算方式固定为：先算每组 `0.5*(A1+A2)/C`，进程内取各组中位数，再跨 3 次独立模型加载取几何平均（GM）。展示的绝对耗时为各加载进程内中位数的跨加载中位数，并在图注/脚本中明确区分。

### 3. [P0] 统一硬件拓扑、基线版本与计时边界
- **硬件与软件口径**：
  - 硬件：单 OS NUMA 节点 Intel Xeon 6982P-C（120 物理核；默认绑定 64 核；48 KiB L1D / 2 MiB private L2 / 504 MiB aggregate L3 / 825 GB/s peak DDR5 / 209.7 TFLOPS BF16 AMX）。**禁止声称跨 OS NUMA 或多 Socket UPI**。
  - 核集合选取（Balanced Binding）：`core_scaling_20261204` 显示原按 CPU 编号顺序切分导致 80 核下前 32 个 worker 在 `cpu/40` 三物理分组上从 `11/11/10` 漂移为 `27/5/0`。修复为**跨三个 40-core 物理域均衡轮询（round-robin）分配核集合**，保证各核数档位及前 32 个 head worker 均匀分布，避免局部带宽/L3 热点。
  - SGLang 版本口径：明确区分“运行宿主为 **SGLang CPU 0.5.22**（`sha256:803a155b...`）+ **SGLang v0.5.23 FLA/Triton GPU KDA 源码 (`297e54fd`) 移植的 CPU 基线**”，并在交付元数据中写死 commit/image SHA，方便论文 §5.1 修正版本表述。
- **6 类计时边界严格不混用**：
  1. `prefill_kernel_ms`：Layer 1 的 KDA **recurrence core**（不含 conv / gate / RMSNorm / 投影）；
  2. `prefill_operator_ms`：完整 KDA prefill 算子（conv + gate/beta/prefix + recurrence core + gated RMSNorm，不含 QKV/O 投影）；
  3. `decode_operator_ms`：完整 KDA decode 融合算子（conv/SiLU + gate/beta/QK norm + recurrence + gated RMSNorm + 同步 dispatch，不含投影；与 `recurrence-only` 严格区分）；
  4. `layer1_ms`：完整 SGLang KDA Decoder Layer 1 inclusive 墙钟（含投影、KDA、残差、norm、MoE）；
  5. `model_forward_ms`：同步完整 `model.forward` 墙钟；
  6. `ttft_ms` (`e2e_prefill_ms`)：客户端观测首 token 到达时间。

### 4. [P0] 强制正确性与零稳态分配核查
- 每次主实验必须自动断言并写入 `publication_check.json`：
  - 同配置下全部 arm 与全部加载的 **输入 token IDs SHA256 一致**、**输出 token IDs 100% 逐位一致**；
  - 同算法变体间输出与状态 **bitwise 一致**，跨算法（`G` vs AMX、`Base` vs `FuseRow1`）满足数值 NRMS `< 2%`（实际目标 `< 0.5%`）；
  - 预热后的所有主计时窗口内，持久 workspace 扩容计数为 **0**、`activation pool miss = 0`；
  - `cached_tokens = 0`（禁用 radix/prefix cache）、严格检查每个请求的实际 `EXTEND` / `DECODE` 步数几何。

### 5. [P1] 严格隔离“工程修复”与“设计优化”
- 公共基线工程（FP32 short-conv、MoE workspace 复用、activation pool、干净 AVX-512 3-kernel GPU decode 基线 `Base`）必须在基线与候选两端完全一致，**绝不将工程修补计入 KDA 算法/架构设计收益**。

---

## 三、分实验包详细需求与修复细则（EXP-1 ~ EXP-5）

### EXP-1：§1 & §3 — 8K Prefill V7 Unchunked 同口径分阶段分解
- **支撑论文位置**：`01_introduction.tex` (L10)、`03_inefficiency_analysis.tex` (§3.1 L58, §3.2 L79/L88)。
- **当前问题**：
  1. 论文 §3 目前引用的 `27.25 ms`（占层 `26.8%`）、`4.12 + 5.00 + 6.52 + 5.19 ms` 来自旧的 **V6 chunked-prefill=4096（两次 4K 合并）**，与 §5 的 **V7 unchunked 8K**（`chunked_prefill_size=-1`，core `27.70 ms`、layer `91.63 ms`）版本和执行方式均不一致。
  2. 旧报告中 `4.12 ms` 实为 `inter 系数 + full inverse` 合计，而 `gpu_cost_detail_20261130`（4K V7 细分）已证实纯块逆仅占其中约 `0.194 ms`、块间系数构造占 `1.797 ms`；`5.00 ms` 中 `U/Z` 两个 GEMM 仅占约四分之一，其余是 `operand/Kend` 准备与物化。论文把 `4.12 ms` 直接写成 `matrix inversion` 容易被审稿人质疑归因夸大。
- **修复与数据产出要求**：
  1. **实验设置**：`P=64`，`B=1`，`L=8192`，**V7 GPU-flow CPU baseline (`G`)**，`chunked_prefill_size=-1`（单次 unchunked `EXTEND`，与 EXP-2 完全同一套代码/输入/环境），`OMP_WAIT_POLICY=ACTIVE`，静默主机。
  2. **产出 1（Layer 1 完整分解表）**：无插桩总耗时 vs 轻量层内插桩的 `input_proj`、`seq_meta`、`short_conv`、`gate/beta/prefix`、`KDA recurrent core`、`gated RMSNorm`、`output_proj`、`MoE routed + shared`、`residual/norm`，给出 `KDA recurrent core` 精确占层比例（用于替换 §1/§3 的 `26.8%`）及精确理论 FLOPs 占比核对脚本（核验 `2.5%`）。
  3. **产出 2（V7 Core 粗+细两级阶段分解表）**：将 `gpu_cost_detail_20261130/kda_gpu_port_v7_detail.cpp` 扩展到 **8K unchunked**，同时输出：
     - **粗阶段 wall**（各阶段关键路径耗时，与无插桩总 core 耗时偏差 `< 3%` 且输出/状态逐位一致）：`Q/K norm`、`diag coeff`、`inter coeff + full inverse`、`operand + U/Z + Kend`、`Stage 2 state scan`、`Stage 3 independent readout`；
     - **细子阶段**（区分 `inter coeff` vs `纯 full inverse`、`U/Z GEMM` vs `operand/Kend`、`snapshot 写/读/重排` vs `Q×gate 重建` vs `readout GEMM`），供论文 §3 准确措辞（例如写成 *inversion & WY prep* 或给出精确子项占比，杜绝误标）。
  4. **产出 3（$V_{\text{mat}}$ 精确张量字节清单）**：从 V7 代码中直接导出 `L ∈ {1K, 2K, 4K, 8K, 16K, 32K}` 下所有跨阶段暂存张量的 shape / dtype / MiB 及总和，精确核对 §3.2 的 `128 MiB` snapshots、`~368 MB (4K)`、`~736 MB (8K)`、以及 §5.3 的 `>1.4 GB (16K)` 和 `~1.1 GB (32K raw activations)`。

---

### EXP-2：§5.2 (`fig:prefill-speedup`) — 64 核单请求 Prefill 长度扫描（1K–32K）
- **支撑论文位置**：`00_abstract.tex`、`01_introduction.tex`、`04_evaluation.tex` (§5.2 L40–50, `fig:prefill-speedup`)、`06_conclusion.tex`。
- **实验设置**：
  - `P=64`（均衡绑定、显式 `OMP_WAIT_POLICY=ACTIVE`），`B=1`，`L ∈ {1024, 2048, 4096, 8192, 16384, 32768}`；
  - `chunked_prefill_size=-1`（严格单次 `EXTEND`），`prefix=0`，`disable_radix_cache=True`，输出 `1` token（无 `DECODE`）；
  - 3 次独立模型加载 × 随机化长度/对照顺序 × 每加载 5 组 `A/C/A`（每臂连续测 3–5 次取臂内中位数，先预热 2 轮）。
- **对比臂**：`G` (V7 GPU-flow C64) vs `Final`（由 **EXP-3 裁决** 最终确定为 `S3` 或 `adaptive_core policy=4`）。
- **必须产出的全部数据项**：
  1. **主收益表（4 层次 × 6 长度）**：`prefill_kernel_ms`、`layer1_ms`、`model_forward_ms`、`ttft_ms` 的 `G ms`、`Final ms`、配对 `×`、3-load min–max 范围、`median A/A`、`max A/A`、`≤5%` 判定，以及 6 长度等权 GM。
  2. **20 层 KDA operator 占比与模型级 Amdahl 对账表**（对应 `prefill_paper_20261203` 的 `model_components.json`）：每长度下 20 层真实累计 `prefill_operator_ms` 占基线 `model_forward_ms` 百分比（用于 §5.2 `24.2%–30.4%` 及 32K 回落趋势）、operator 节省 ms、model 节省 ms、其余模块差值 ms、Amdahl 预测加速比 vs 实测 model 加速比。
  3. **长文本构造抽查（P1，仅需 1 个长度如 8K 或 16K）**：当前 16K/32K 是 6843-token ServeGen 序列循环续接。抽查 1 组非循环自然长文档（如 8K/16K）与循环序列对比 `G → Final` 加速比，确认 MoE 路由/时延趋势无系统性偏差（结论写入报告供审稿答辩备用）。

---

### EXP-3：§5.3 (`fig:prefill-ablation`) — 64 核 Prefill 机制消融 & Private vs. Shared 终局裁决
- **支撑论文位置**：`03_design.tex` (§4.1–4.2)、`04_evaluation.tex` (§5.3 L55–74, `fig:prefill-ablation`)。
- **当前最紧迫的两个硬伤**：
  1. **缺少直接配对 `G → S2 (+Chunk-Serial)`**：当前 `fig:prefill-ablation` 展示 `Baseline (G) → +Chunk-Serial (S2) → +Value-Split (S3)`，但 `prefill_paper_20261203` 没有跑直接配对 `G → S2`。
  2. **Private L2 Prep (`S3`) vs. Shared Prep (`policy=4`) 存在公开自相矛盾**：
     - 论文 §4.2 & §5.3 L68 引用旧 `intra_head_allocation_fix_20261202`（8K `A8 vs T8`），宣称 *"private L2 preparation outperforms a barrier-synchronized shared-prep variant by 1.09×"*；
     - 但同仓库 `adaptive_core_20261204`（`shared_team.inc`, `policy=4`）在 64 核 16K 用双槽 `W=8` 轮流共享准备 + head 内轻量团队屏障，**反超 `S3` 达 `1.288×`**（`18.43 → 14.81 ms`，完整 KDA 算子 `1.204×`）！这两组结论互相打架，投稿前**必须彻底裁决统一**！
- **必须执行的两步实验**：
  - **Step 3A（先跑裁决对照，耗时短，决定论文最终方案）**：
    - 在真实全模型 64 核 serving 环境下（静默、`OMP_WAIT_POLICY=ACTIVE`），直接配对测试 **`S3 (C32/pv2/private W8)` vs `SharedTeam (adaptive_core policy=4, C32/pv2/shared W8)`**，至少覆盖 **`L ∈ {1K, 4K, 8K, 16K, 32K}`**（重点看 1K/4K 是否因团队同步变慢，以及 8K/16K/32K 尤其 32K 去掉重复 DDR5 读后是否全面胜出），同时输出 `kernel`、`layer`、`model`、`TTFT` 与 `A/A`、token parity。
    - **裁决出口**：
      - 若 `SharedTeam (policy=4)` 在 1K–32K（或 4K–32K 且 1K 不明显劣化）全面稳定领先 `S3`，则升级为 **EXP-2 / EXP-3 / EXP-5 的统一最终方案**（同步在论文 §4.2/§5.3 将 “private vs shared” 替换为 “naive global-barrier shared vs double-buffered per-head local-team shared”，与 §5.5 自适应核数扩展浑然一体！）；
      - 若 1K–4K 同步代价明显或论文决定锁定 sync-free `S3` 作为 64 核主方案，则必须用同代码/同噪声口径在 8K（与 16K）重测 `S3 vs T8 (naive shared)` 并明确标注 `T8` 与 `shared_team` 的设计边界。
  - **Step 3B（完整直接配对消融矩阵，`L ∈ {1K, 2K, 4K, 8K, 16K, 32K}`, `P=64, B=1`）**：
    - 以下每条边都必须有**同进程直接配对 `A/C/A`**（满足 Part 1 噪声门槛）：
      1. **`G → S2`（新增必跑！）**：对应 `fig:prefill-ablation` 第一跳 `Baseline → +Chunk-Serial`；
      2. **`S2 → Final`**：对应 `fig:prefill-ablation` 第二跳 `+Chunk-Serial → +Value-Split`（若 Final=`SharedTeam`，同时补一条 `S3 → SharedTeam` 拆解重复 prep 消除收益）；
      3. **`G → Final`**：直接端到端总收益（即 EXP-2 主线，**严禁**由前两跳相乘替代）；
      4. **`G → S64`**（同 `C=64` 控制，证明主收益来自去逆与去 staging 而非调 `C`）；
      5. **`S64 → S1`**（`C64 → C32` 净影响，验证低噪下 4K/8K 是否不再出现 `0.985×` 和 `119.3%` A/A）；
      6. **`S1 → S2`**（`W=1 → W=8` 净影响，验证低噪下 1K–32K kernel/layer/model 的真实收益，确认 32K 是否仍为 `~0.99×` 并如实解释）。
    - 每条边均输出 `kernel` / `layer` / `model` / `TTFT` 四项的配对 `×`、绝对 ms、3-load 范围、`median/max A/A`。

---

### EXP-4：§3.3 & §5.4 (`fig:decode-speedup`) — 64 核 Batched Decode 与冷缓存诊断
- **支撑论文位置**：`01_introduction.tex` (L10)、`03_inefficiency_analysis.tex` (§3.3 L117)、`04_evaluation.tex` (§5.4 L76–97, `fig:decode-speedup`)。
- **当前 Conduction 致命漏洞（必须全部修复）**：
  1. **`decode_paper_20261203/run_serving.py:L43` 使用 `[SOURCE] * B` + `temperature=0`**：
     - 同一 batch 内 `B` 个请求完全相同，每一步隐藏态与 MoE 路由完全重合，所有 `B` 个 token 命中**同一组专家**！
     - 直接后果：`B=1 → B=16` 时 48B MoE 的 `layer ms` 只从 `1.48 ms` 涨到 `2.24 ms`（16× batch 仅涨 1.5×），**严重低估真实 MoE 耗时，并人为拉高了 KDA decode 占 layer 比例（`7.1% → 9.7%`）**。这是极其明显的实验设定漏洞！
  2. **`B=4` 与 `B=8` 的 `layer ms` 倒挂（`2.007 ms > 1.945 ms`）与 `B=16` `Layer × = 0.9962×`**：怀疑外部 GEMM 在 `M=4` 处的 dispatch 切换叠加 `[SOURCE]*B` 失真与 15–22% 噪声所致。
  3. **10/10 单元 A/A 超标（`14.3%–23.0%`）且 `OMP_WAIT_POLICY=unset`**。
- **修复与数据产出要求**：
  1. **真实多样化 Batch Prompt（P0 强制）**：
     - 从 ServeGen 数据集中选取 **16 条互不相同的真实请求**，各自截断/构造成精确 **128 input tokens**（确保 16 条 prompt 的 token IDs 互异且每步触发真实多样的 MoE 路由）；
     - 对 `B ∈ {1, 2, 4, 8, 16}`，取前 `B` 条 prompt（冻结保存 `prompts_b16.json` 及 SHA256，全 arm 逐位一致），`temperature=0`，生成 `64` tokens（`1` prefill + `63` 纯 `DECODE` 步，无 mixed batch，`cached_tokens=0`）。
  2. **OpenMP 与采样修复（P0 强制）**：
     - 显式设置 `OMP_WAIT_POLICY=ACTIVE`、`OMP_PROC_BIND=true`、64 核均衡绑定；
     - 3 次独立模型加载 × 随机化 `B` 顺序 × 每加载 5 组 `Base / FuseRow1 / Base`（每臂连续跑 3 轮或保证每步 63 次 decode 的均值足够稳定，保留全部样本），目标 `max A/A ≤ 5%`。
  3. **必须产出的 Serving 主数据（对应 `fig:decode-speedup`）**：
     - 每个 `B ∈ {1, 2, 4, 8, 16}`：`Base` vs `FuseRow1` 的 **`decode_operator_ms` (µs/步)** 与 **`layer1_ms` (ms/步)**（除以 63 得每步 batch 时延），以及配对 `×`、3-load min–max、`median/max A/A`、5-batch 等权 GM；
     - **真实 KDA decode 算子占 Layer 1 比例**（Base vs FuseRow1，用于更新 §1 L10 与 §5.4 L95 的占比数字）；
     - **Layer 1 诊断子项记录（额外 1 轮轻量插桩，不混入主计时）**：记录 `input_proj` / `decode_operator` / `output_proj` / `MoE` 随 `B=1..16` 的变化，确认 `layer ms` 单调性并解释任何 GEMM 拐点。
  4. **必须产出的隔离冷缓存诊断数据（支撑 §3.3 L117 & §5.4 L96–97）**：
     - 在静默环境下复核/重跑 `decode_custom_20261202` 的冷缓存 replay（`>2×L3 = 1152 MiB` 刷缓存 + `clflushopt`/`sfence`，`B ∈ {1, 2, 4, 8, 16}`），确保 `max A/A ≤ 5%`，输出干净数值表：
       - `Base → FuseRow1` 在 **`OMP_WAIT_POLICY=ACTIVE`** 下的加速比（对照当前 `1.26–1.70×`）；
       - `Base → FuseRow1` 在 **`OMP_WAIT_POLICY=PASSIVE`** 下的加速比（对照当前 `2.16–3.37×`）；
       - `B=1` 2-core 拆头 `FuseAlg2 → Team64`（`ACTIVE` 下对照当前 `0.93×`）；
       - 内循环 L1 消融 `Base → Row1`、`Row1 → Alg1 / Row2`（对照当前 `1.00–1.03×`）。

---

### EXP-5：§5.5 (`fig:core-scaling`) — 多核预算扩展性（32 / 48 / 64 / 80 物理核）
- **支撑论文位置**：`04_evaluation.tex` (§5.5 L99–121, `fig:core-scaling`)。
- **当前 Conduction 核心漏洞（必须修复）**：
  1. **Prefill 32 核硬跑静态 `S3 (pv=2)` 造成 1.58× 人为劣化**：
     - 32 核上 `H=32` 已经满核，硬跑 `pv=2` 强迫每个核做 2 次重复 prep，耗时 `34.98 ms`，而同分支 `adaptive_core_20261204` 测出 32 核 `pv=1` 仅需 **`23.18 ms`**！把人为变慢的 32 核当分母去算 `32→64` 的 `1.95×` 扩展比严重失真；48 核因 64 任务无法整除卡在 `34.70 ms`；80 核空转 16 核停在 `18.68 ms`。
  2. **Decode 核数扫描只测了 `B=1`（32 个任务）**：
     - `FuseRow1` 在 `B=1` 下只有 32 个 whole-head 任务，48/64/80 核全是负扩展（`70.2 → 72.7 → 82.4 → 78.5 µs`，`0.85×`），无法证明 Decode 在真实多请求场景下的多核扩展性。
  3. **17/20 单元未通过 5% A/A 门槛（最高 `29.0%`）+ `OMP_WAIT_POLICY=unset` + 跨物理域绑定不均**。
- **修复与数据产出要求**：
  1. **物理核绑定规范**：`P ∈ {32, 48, 64, 80}` 全部采用**跨 3 个 40-core 物理域均衡轮询分配**（如 32 核 `11/11/10`，48 核 `16/16/16`，64 核 `22/21/21`，80 核 `27/27/26`，且 OpenMP thread 编号按轮询交错排布，确保前 32 个 worker 始终均衡落在三个物理域上！），显式固定 `OMP_PLACES`、`OMP_PROC_BIND=true`、`OMP_THREAD_LIMIT=P`、`OMP_WAIT_POLICY=ACTIVE`。
  2. **Prefill 16K (`B=1`, `L=16384`) 扩展方案（按 EXP-3 裁决二选一，强烈推荐方案 A）**：
     - **方案 A（推荐）**：以 `adaptive_core_20261204` 的**核数预算感知策略**（`P=32: pv=1/RV128`；`P=48/64/80: 1/2/3-member fixed-worker shared W8`）作为最终系统曲线，在真实全模型 serving 中测 `G` vs `Adaptive-Final` 在 `32/48/64/80` 核的 `prefill_kernel_ms`、`layer1_ms`、`model_forward_ms`；**同时保留一条静态 `S3 (fixed pv=2)` 对比线**（证明静态 2-way split 存在 32 核冗余、48 核尾部和 80 核闲置，而预算感知策略实现平滑单调扩展到 80 核！）。
     - **方案 B（若论文锁定无自适应静态 `S3`）**：必须补测 **`S2 (pv=1)` 在 32 核** 作为参考点并在图/文中明确标注 `S3` 在 32 核的冗余开销，**禁止将 `34.98 → 18.54 ms` 表述为真实 `1.95×` 多核扩展**。
  3. **Decode 核数扩展（保留 `B=1` + 新增 `B=4` 或 `B=8`！）**：
     - **Curve 1（`B=1`，128 in / 64 out）**：`Base` vs `FuseRow1` 在 `32/48/64/80` 核的 `decode_operator_ms` 与 `layer1_ms`，用于验证 $BH=32$ 饱和边界及基线三屏障在多核下的劣化放大；
     - **Curve 2（新增必跑：`B=4` [128 heads] 或 `B=8` [256 heads]，使用 EXP-4 的真实多样化 ServeGen prompts！）**：确保 $BH \ge 80$，在 `32/48/64/80` 核下测 `Base` vs `FuseRow1` 的 `decode_operator_ms` 与 `layer1_ms`，真正展示 Whole-Head Decode 的正向多核扩展能力！
  4. **验收**：同核数配对 `A/C/A` 完整记录 `median/max A/A`（不再因单对偶发 SMT 波动阻断实验）；跨核数相对 32 核的扩展比按同 replicate block 计算并报告 3-block min–max。

---

## 四、两项核心异常现象的重点复测与根因排查（仅在最新修正代码上执行）

> **执行红线**：**严禁回退到旧代码验证旧问题！** 以下两项排查必须**直接在最新修正后的代码（`paper_clean_20261207`：均衡跨物理域绑核 + `OMP_WAIT_POLICY=ACTIVE` + 辅助线程隔离 + 互异 ShareGPT prompts + V7 grow-only buffer 修复）**上跑正式实验后观察：
> - **若现象在新代码下已经消失**：最好，直接采用新数据，无需再花时间复现旧问题；
> - **若现象在新代码下依然存在**：再按下列维度定向找实证根因（避免论文里靠猜测强行解释）。

### 现象 A：Prefill Kernel 加速比在 1K→32K 呈“先增再降”（8K–16K 达峰、32K 回落）
- **旧数据表现**：64 核 `G → S3` 加速比从 1K (`2.66×`) → 8K (`3.21×`) → 16K (`3.12×`)，但到 32K 回落到 `2.93×`（同期 `S2 → S3` 从 16K `1.25×` 掉到 32K `1.18×`，`S1 → S2` 在 32K 跌至 `0.99×`）。
- **新代码复测与根因定位要求**（若 EXP-2 / EXP-3 新数据中 32K 加速比仍明显低于 8K/16K）：
  1. **定位变慢方与发生阶段**：对比 8K / 16K / 32K 下 `G`、`S1`、`S2`、`S3`（及 `Shared`）各自的 **单 token 摊销耗时（µs/token）**，先明确究竟是基线 `G` 在 32K 摊薄变快，还是候选在 32K 变慢；并确认掉速具体出在 `S1`（主循环）、`S1→S2`（`W=8` 窗口）还是 `S2→S3`（`pv=2` 私有双读）。
  2. **验证双 worker 重复读带宽争抢假设**：对比 32K 下 `S3 (private W8)` 与 `Shared (policy=4)`（后者消除两个 sibling worker 对 32K 约 `1.28 GiB` raw inputs 的重复读取），看 `Shared` 是否能消除或显著减轻 32K 掉速。
  3. **排查阶段拆分与频率变化**：在 16K vs 32K 上轻量采集 `prep` vs `consume` 分段耗时，并读取活跃核的实时运行频率（`scaling_cur_freq` / `aperf` / `mperf`，排除 32K 长耗时触发热降频或 AMX 频档下调）；若容器内 `perf` 可用，补采 LLC miss / DRAM 带宽读数作为实证依据。

### 现象 B：Core-Scaling 中 Decode 用了更多核（32 → 48 → 64 → 80 核），Latency 反而变慢
- **旧数据表现**：`core_scaling_20261204` 中 Decode `B=1` 的 `FuseRow1` 时延从 32 核 `70.2 µs` 退化到 48 核 `72.7 µs`、64 核 `82.4 µs`、80 核 `78.5 µs`（加核反而变慢 `12%–17%`）。
- **新代码复测与根因定位要求**（直接看 EXP-5 新数据中的 `B=1` 与 `B=4`）：
  1. **先确认旧 bug 修复是否已消除该问题**：旧代码中 80 核下前 32 个 worker 发生拓扑漂移（从 `11/11/10` 挤成 `27/5/0`）且 `OMP_WAIT_POLICY=unset`，新代码已全部修复。先观察新数据里 `B=1` 在 32→80 核是否已基本持平，且 `B=4`（128 heads）是否随核数单调加速。
  2. **若新代码上仍出现“核越多反而越慢”，按三项顺序定位**：
     - **空闲核进 OpenMP Barrier 验证（重点针对 `B=1`，因 $BH=32 < P$）**：对比默认 `P` 线程进入并行区 vs 显式按任务数裁剪线程 **`num_threads(min(P, B*H))`**（不唤醒空闲的 `P-32` 个线程参与 fork/join barrier）。**若加上有效线程裁剪后 `B=1` 在 48/64/80 核不再变慢，可直接将其合入 `FuseRow1` 作为正式实现优化！**
     - **对比 `B=1`（32 tasks）与 `B=4`（128 tasks ≥ 80 核）**：区分是“任务数小于核数时的空转同步代价”，还是“满任务下仍存在跨物理域访问 / 带宽争抢”。
     - **排查多核频率与同步开销**：记录 32/48/64/80 核执行期间的活跃核实时频率（all-core turbo drop）及单次 OpenMP barrier 开销，确认具体主导因素。

---

## 五、推荐执行顺序与工期控制（2026-12-07 更新：解锁全量采集）

鉴于 `paper_clean_20261207` 已完成所有工程修补与功能/数值验收，**不再因 Stage 0 偶发 `max A/A > 5%` 阻断后续实验**，直接按以下顺序推进：

1. **Stage 1 — Private (`S3`) vs Shared (`policy=4`) 裁决（约 1–2 小时）**
   - 执行 `adjudication.json`：在最新代码 64 核 serving 下直接配对 `S3` vs `Shared`（1K/4K/8K/16K/32K），重点同时观察 32K 下 `Shared` 对“先增再降”（现象 A）的改善幅度；与论文作者拍板 `Final` 选 `S3` 还是 `Shared`。
2. **Stage 2 — EXP-1 + EXP-4（约半天）**
   - 跑 **EXP-1**（`exp1_layer.json`：V7 unchunked 8K Layer 1 + Core 粗/细分解）→ 直接定稿 §3；
   - 跑 **EXP-4**（`decode.json` + `exp4_layer_detail.json` + 冷缓存 `ACTIVE/PASSIVE` / `Team64` / `D2`）→ 直接定稿 §3.3 & §5.4。
3. **Stage 3 — EXP-2 + EXP-3（约 0.5–1 天）**
   - 跑 `prefill_matrix.json` + `natural_check.json`（务必含直接配对 `G → S2`；为控工期，16K/32K 可采用 `3 loads × 3 pairs × 3 samples/arm`，其余长度 `3 loads × 5 pairs × 3–5 samples/arm`）。
   - 跑完立即检查**现象 A（32K 是否仍先增再降）**；若仍存在，按第四节做针对性排查。
4. **Stage 4 — EXP-5（约半天）**
   - 跑 `scaling{32,48,64,80}.json`（Prefill 16K + Decode `B=1` 与 `B=4`）。
   - 跑完立即检查**现象 B（Decode 多核是否仍变慢）**；若仍存在，按第四节做针对性排查（含 `num_threads(min(P, B*H))` 验证）。

---

## 六、单次实验交付物与自检清单（Acceptance Checklist）

每个实验包推送时，必须附带以下文件并通过自检：

- [ ] `evidence/REPORT_CN.md`：包含全部主表、消融表、A/A 统计、以及针对**现象 A（Prefill 32K 趋势）**与**现象 B（Decode 多核趋势）**的观察结论或根因排查记录。
- [ ] `evidence/*.csv` + `evidence/paired.json`：可直接供画图脚本读取的干净数值表与原始逐组配对记录（无删样本）。
- [ ] `evidence/publication_check.json`：程序自动校验并记录以下全量字段：
  - [ ] `host_idle_check`（加载前后宿主机非测试核负载与 SMT 环境记录）
  - [ ] `omp_env`（`OMP_WAIT_POLICY=ACTIVE`, `OMP_PROC_BIND=true`, `OMP_PLACES`, `OMP_THREAD_LIMIT`）
  - [ ] `worker_cpus_balanced`（实测每个 worker 的物理核 ID 及三域分布计数）
  - [ ] `prompt_sha256`（验证同配置全 arm 逐位一致；Decode 验证 `B` 条 ShareGPT prompt 互异而非 `[SOURCE]*B`）
  - [ ] `token_parity == 100%`（所有请求、所有 arm、所有加载输出 token IDs 逐位一致）
  - [ ] `numerical_nrms_pass == true`（同算法逐位一致，跨算法 NRMS `< 2%`）
  - [ ] `steady_workspace_growth == 0` 且 `pool_miss == 0`
  - [ ] `aa_summary`（如实记录每单元格 `median_aa_pct`、`max_aa_pct`、`passed_pairs / total_pairs` 与 `3-load min–max`，**仅作透明记录、不触发阻断**）
  - [ ] `direct_paired_only == true`（论文引用的每一对比较均为同进程直接配对 `A/C/A`，无乘法拼接）
  - [ ] `source_and_binary_sha256`（冻结源码、编译产物、Docker image ID、模型 revision）
