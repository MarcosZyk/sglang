# Prefill：GPU 数据流 CPU port 的实现与 profile（2026-11-28）

## 结论先行

这里的“naive 移植”指 **沿用 SGLang/FLA GPU 的 KDA 阶段组织和全局中间量**，不是故意使用低效 CPU 指令。当前公平基线已经完成正确性修复、stock AMX BF16 GEMM、AVX-512/ATen 向量原语、64 核亲和性和参数调优；短卷积与 gate 存储策略是所有 core 臂共用的工程。核心二进制为 `kda_gpu_tuned_pad.so`，SHA256 `68e73624eca1e14d5cda617ff4d42998ffca8c82b080af994ae19d0e9d6079f6`。

在 A3B 的实际 M_B4_equal prefill 中，CPU port 的所选 layer 1 有约 **34.6%** 时间处于四段 KDA backend graph，recurrence core 本身约 **7.4%**。诊断中 graph 的最大项是短卷积 45.99 ms，其次是 recurrence 17.36 ms、backend residual 10.89 ms、gate/β 准备 6.47 ms。B4 的第一次 4096-token forward 承担了整个 prefill graph 的约 86%。

内部 operator profile 显示：B4 首次 forward 的 GPU-flow core 保留约 **373.9 MiB 源码级全局 workspace**，八个阶段各有独立的并行区；仅阶段计时中，state/snapshot、diagonal、inverse、recompute 和 readout 都在 1.85–2.58 ms。八段之外还有约 **5.29 ms**；每次 profile 恰有 8193 次 minor page fault，而源码在八段之前分配并清零一个 32 MiB BF16 输出。这个现象支持输出页分配/触碰是重要入口成本，但残差还含检查、workspace 和 observer 开销，尚未被单独隔离。

## 1. Baseline 身份与边界

- GPU 来源：SGLang v0.5.23 的 FLA/Triton KDA，commit `297e54fd105e974cdf401e5b4d20253a22c16f90`。我们自己的 CPU port，不是 upstream 原生 CPU KDA binding。
- 实际 serving：安装包 sglang-cpu 0.5.22，经进程内 adapter 选择 GPU-flow core。当前 port 的统一参数为 `C64 / state tile64 / readout tile128 / dot N64 / inverse padding16`；padding 与 tile 参数调整不删除 GPU 阶段或中间量。
- 数值接口：BF16 Q/K/V `[T,32,128]`、已激活 FP32 log-gate `[T,32,128]`、FP32 β `[T,32]`、FP32 recurrent state `[slot,32,128,128]`。core 返回新分配的 BF16 output 并原位更新 state。
- 一层完整执行路径：QKV/gate 输入投影 → FP32 权重四点短卷积 → gate/β 准备 → 本报告的 KDA recurrence core → gated norm/输出投影 → MoE。输入投影、短卷积、gate/β、MoE 不在下表的八段 core 计时内。
- B4 的现行公平 baseline 在长 prefill 使用逐位一致的单份 owned gate；B1 使用原准备。两者都使用相同的 FP32 权重 W4 短卷积。gate 存储和卷积属于共同 CPU 工程，不能归为 AMX recurrence 贡献。

## 2. Prefill core 的实际实现

| 顺序 | port 中的工作与并行轴 | 产生/消费的主要数据 |
|---|---|---|
| 1. Q、K normalization | 两次独立 `at::parallel_for(T×H)`；标准 ATen reduction，分别写 BF16 Qn、Kn | 两份完整 Qn/Kn |
| 2. Gate prefix | `at::parallel_for(chunk×H)`；每个 chunk/head 沿 token、key channel 扫描 FP32 log-gate | 完整 FP32 prefix |
| 3. Diagonal coefficients | 当 `NT×H>256` 时，按 token/head row 并行，构建 16-token 子块的对角项与因果 QK 系数 | FP32 diagonal、BF16 F 的部分 |
| 4. Inter coefficients + inverse | 按 chunk/head 并行；stock CPUBlas BF16 pack/BRGEMM 与 FP32 dot，形成跨 16-token 子块系数和完整 64×64 inverse | BF16 F、完整 BF16 inverse；小 grid 时还融合 recompute |
| 5. Large-grid recompute | 大 grid 再次按 chunk/head 派发；从 inverse 形成 U、Z、weighted end keys | 三份完整 BF16 张量 |
| 6. State recurrence + snapshots | `(sequence,head,value tile64)`；同一任务顺序遍历该状态的 chunks，产生 Delta，更新 FP32 state | 每 chunk 的 BF16 incoming-state snapshot 和 Delta |
| 7. Readout | 独立 `(chunk,head,value tile128)` 网格，重读 snapshot/Delta，写 BF16 output | 新分配的完整 output |

Q/K 分开、全局 prefix、完整 inverse、U/Z/Delta/snapshot 物化以及独立 state/readout 是这里“GPU 数据流”的准确含义。通用 Dense 适配器在每个 dot 内做必要 BF16 转换、stock packing 与 BRGEMM，未做 producer→VNNI 布局融合。每次 dot 中转换、packing 和乘法的各自占比，现有八段计时还不能分开。所有本报告形状均满足 `NT×H>256`，因此真的执行 diagonal 与 large-grid recompute 两个独立阶段。

## 3. Serving 层级 profile

以下是 **一轮 Docker 模型加载、三次交错时间重复** 的带插桩组成诊断，模型为 Kimi-Linear-48B-A3B-Instruct 的 decoder layer 1。B1 取完整层时钟居中的 A/B 平均重复，B4 取完整层时钟居中的 owned-gate+GPU-flow-core 重复；每列是同一重复的互斥时钟，能相加到 layer 总和。它是组成诊断，不与后文独立 operator 毫秒或正式无分项插桩的毫秒相加。

| Layer 1 prefill 分项 | M_B1，1×1286 | M_B4_equal，实际 4096+1048 |
|---|---:|---:|
| 输入 QKV/gate 投影 | 23.725 ms | 43.880 ms |
| 短卷积 | 12.105 ms | 45.992 ms |
| Gate/β 准备 | 8.223 ms | 6.466 ms |
| GPU-flow recurrence core | 4.074 ms | 17.355 ms |
| Backend residual（状态/输出衔接及未包裹操作） | 4.631 ms | 10.892 ms |
| 输出 norm + 投影 | 3.070 ms | 9.885 ms |
| Attention 其余 | 0.120 ms | 12.917 ms |
| MoE | 26.087 ms | 85.016 ms |
| Layer 其余 | 0.374 ms | 0.980 ms |
| **完整 layer 1** | **82.409 ms** | **233.383 ms** |

B1 的四项 backend graph 合计 29.032 ms（层占比 35.2%）；B4 为 80.705 ms（34.6%）。B4 的 core 层占比为 7.4%，短卷积为 19.7%。`Backend residual` 不是纯状态拷贝；这里的 MoE 是整个 FFN。上述插桩时钟相对正式未插桩时钟偏高，不能替代正式收益口径。

B4 的两次实际 prefill forward 在代表性重复中分别为：

| B4 forward | append 几何 | 完整 layer | 四项 backend graph | 卷积 | gate/β | core | backend residual |
|---|---|---:|---:|---:|---:|---:|---:|
| 首次 | `[1286,1286,1286,238]` | 196.351 ms | 69.779 ms | 39.165 | 6.034 | 13.910 | 10.670 |
| 续写 | `[1048]`，prefix 238 | 37.032 ms | 10.926 ms | 6.827 | 0.432 | 3.445 | 0.223 |

## 4. 同一 tuned port 二进制的内部阶段 profile

这是**另一个 Docker operator replay**：使用训练得到的 A3B layer 0 操作数、与实际 serving 相同的 prefill forward 几何；B4 续写从首次 forward 的第四个 state 接续，但因为保存的 trace 仅 4096 token，续写操作数循环复用 trace。64 个物理核跨三个 physical domain 均衡绑定。每个形状的未插桩 core 用三窗口交错 A/B 控制；八段 profile 另跑 12 次。profile 接口与正式 core 接口的输出和 state 均逐位相同。下表毫秒为各自样本的中位数，逐行中位数之和不要求等于 wall 中位数。

| Core 阶段，ms | B1 1286 | B4 首次 4096 | B4 续写 1048 |
|---|---:|---:|---:|
| Q normalization | 0.215 | 0.330 | 0.179 |
| K normalization | 0.263 | 0.328 | 0.204 |
| Gate prefix | 0.249 | 0.502 | 0.207 |
| Diagonal coefficients | 0.851 | 2.277 | 0.686 |
| Inter coefficients + inverse | 0.942 | 2.350 | 0.629 |
| Large-grid recompute | 0.714 | 1.856 | 0.567 |
| State recurrence + snapshots | 0.911 | 2.576 | 0.668 |
| Readout | 0.729 | 1.853 | 0.573 |
| 八段合计，中位样本 | 4.909 | 12.216 | 3.706 |
| 八段外入口/输出及 observer 残差，中位样本 | 1.122 | 5.290 | 0.187 |
| 带 observer 完整 core wall | 6.128 | 17.413 | 3.908 |
| **无 observer 完整 core wall** | **4.640** | **17.113** | **4.010** |
| A/B 最大相对偏差 | 6.2% | 1.1% | 4.5% |

B1 有一个窗口超过历史 5% A/B 稳定性门槛，因此它的内部阶段值只用于定性诊断。B4 两个 forward 的交错 A/B 通过该门槛。阶段计时包含各自 `parallel_for` 派发、算术、通用 packing 和读写；不是 PMU 硬件事件，也不能单凭耗时断言 cache miss 或 AMX 利用率。

### 源码级全局 workspace

`Work::size` 对每个形状持有以下逻辑数组；这里是按源码长度计算的字节数，**不是实际 DRAM 传输量或进程 RSS**。thread-local 缓存可能保留更大的 capacity。

| 数组组，MiB | B1 1286 | B4 首次 4096 | B4 续写 1048 |
|---|---:|---:|---:|
| BF16 Qn + Kn | 20.09 | 64.00 | 16.38 |
| FP32 gate prefix | 21.00 | 67.00 | 17.00 |
| FP32 diagonal | 2.63 | 8.38 | 2.13 |
| BF16 F + inverse | 10.50 | 33.50 | 8.50 |
| BF16 U + Z + end key + Delta | 42.00 | 134.00 | 34.00 |
| BF16 incoming-state snapshots | 21.00 | 67.00 | 17.00 |
| **合计** | **117.22** | **373.88** | **95.00** |

B4 首次 forward 有 67 个 chunk、2144 个 chunk/head job；B1 是 21/672，B4 续写是 17/544。B4 首次的 state 阶段只有 `4×32×2=256` 个 value-tile job，而 readout 阶段有 2144 个 job；B1/续写的 state 阶段各只有 `1×32×2=64` 个 job。CPU 每核 L2 为 2 MiB，故这些全局数组需要跨 cache 层次流转；但目前没有 PMU miss/bandwidth 数值，不能把其完整体积等同于 DRAM 流量。

### 八段之外的输出页成本

源码在八段计时之前执行 `at::zeros(q.sizes())`。B4 首次的 BF16 output 正好是 `4096×32×128×2 = 32 MiB`，约 8192 个 4 KiB 页；12 次 observer 样本每次均记录 8193 次 minor page fault，且八段外残差中位数 5.29 ms。B1 的 10.05 MiB output 在部分样本有约 2540–2572 次 minor fault；B4 续写的 8.19 MiB output 在后续大多数样本没有 fault，残差约 0.19 ms。这强烈指向输出分配/页触碰成本。该残差还含输入检查、workspace 管理和 observer 产物；尚未逐项测定，也不能把省略零初始化视作免费优化。

## 5. 正式无分项插桩口径

下列绝对数值来自三次独立 Docker 模型加载、A/B 包夹的最新公平 serving campaign；这里只列 CPU port 本身，方便与组成诊断建立边界。B4 的 kernel/layer 是 offered cohort 内两次 prefill forward 的所选 layer 1 累计 wall，E2E 是请求中位 TTFT。

| Metric | M_B1 CPU port | M_B4_equal CPU port |
|---|---:|---:|
| prefill-kernel | 4.487 ms | 18.753 ms |
| prefill-KDA-layer | 57.817 ms | 251.741 ms |
| e2e-prefill | 1414.012 ms | 5258.081 ms |
| decode-kernel | N/A（本报告限定 prefill） | N/A |
| decode-KDA-layer | N/A | N/A |
| e2e-decode | N/A | N/A |
| e2e-total | N/A | N/A |

正式 B1 prefill-kernel 的 A/B 相对差异跨进程为 8.2%–25.8%，B4 为 5.7%–12.2%；正式 campaign 的绝对中位数适合描述规模，不能拿它们与单进程带插桩分项做逐毫秒归因。

## 6. 现在能归因到哪里

1. **已证实的执行结构：**独立 normalization、prefix、系数/inverse、recompute、state、readout 的 CPU 阶段，以及数百 MiB 的全局中间量来自保留的 GPU-flow 数据生命期。源代码和八段 profile 一致。
2. **已证实的入口开销：**B4 首次 forward 在八段前的输出分配/触页与约 8193 次 minor fault 同时出现。要单独量化 zero-init、allocator、页错误和 workspace 管理，还需要隔离实验。
3. **合理但未证明的硬件机制：**通用 BF16 packing 的重复成本、全局张量的 cache/DRAM 压力、state/readout 分阶段交接，是 AMX CPU 值得重设计的候选；当前没有逐 dot packing 计时或 PMU traffic/miss 证明。后续消融应只用现有 B1/B4 几何，不增加负载类型。
4. **贡献定位：**FP32 权重短卷积、owned gate 和输出页管理属于高效共同 CPU baseline；局部 operand 生产/复用、状态归属、直接 residual solve 和流式 readout 才是 AMX KDA core 的设计变量。

## 证据文件

- 当前精确二进制的原始 operator profile：`results/prefill_naive_profile_20261128_v2/profile.json`；首轮非交错 pilot 保留在 `results/prefill_naive_profile_20261128/profile.json`。
- 当前 CPU port 源码快照：`sources/kda_gpu_tuned_pad.cpp`，serving 调度：`sources/kda_runtime.py`，固定参数：`results/prefill_naive_profile_20261128_v2/SELECTED_PARAMETERS.json`。
- 真实 serving 层级拆分：`results/M_B1_v1/analysis.json`、`results/M_B4_equal_v1/analysis.json` 及对应 `profile.jsonl`/`geometry.jsonl`。
- 最新无分项插桩 serving：`results/graph_joint_fair_v1/SUMMARY.md`、`analysis.json`。
- GPU→CPU 代码映射与公平性：`sources/GPU_PORT_SOURCE_MAPPING.md`、`GPU_PORT_BASELINE_CONTRACT.md`。
