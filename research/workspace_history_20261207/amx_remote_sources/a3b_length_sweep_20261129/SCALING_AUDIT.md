# A3B KDA layer 的长度扩展检查（2026-11-29）

## 结论修正

先前的“recurrence core 占比在 1K 达峰、随后下降”**不是 KDA 算法或 AMX recurrence 的固有规律**。默认进程分配器在较大中间张量上引入大量 minor page fault 和释放开销，推高了 1.5K–4K 的输入投影、短卷积、输出 norm 与未单列的调用余量。它们构成了原报告中的分母突增。保持大块内存可复用的诊断对照使目标层的 page fault 归零，recurrence 占比随长度从 1K 的 **18.2%** 升到 2K 的 **20.9%**、4K 的 **28.4%**；recurrence 本身仍近似随 token 数增长。

这个发现改变了原长度扫描的解释：原时钟真实反映了**默认 allocator 下的当前实现**，但不能用于声称 KDA core 在长序列下自然失去权重，也不能把投影跃升归因给 AMX cache 或矩阵算法切换。

## 实验与验证边界

官方 A3B BF16，KDA/MoE decoder layer 1，batch 1、64 核、同一长文本的 token 前缀、输出 1 token；当前 GPU-flow CPU KDA baseline 与 MoE 可复用工作区均不改。原扫描有 2 次独立模型加载、每长度 16 条正式样本。本次增加 1536 和 3072 tokens，在 Docker 中用同一计时插件比较一份**干净的默认 allocator 进程**（每长度 4 条正式样本）和 **2 次独立加载的内存保留对照**（共每长度 8 条正式样本）。另一次探索性默认进程曾与隔离微基准短暂重叠，**未进入下列主汇总**。

对照只在 SGLang server 进程启动时设置 `MALLOC_MMAP_THRESHOLD_=134217728` 与 `MALLOC_TRIM_THRESHOLD_=1073741824`。这两个进程级参数是诊断手段，不是 KDA kernel redesign，也未作为最终生产配置。模型 revision、Docker image digest、KDA/卷积源码与 MoE 二进制、serving 命令和每个长度的输出 token ID 在对照间一致。目标层始终只有一次 `EXTEND`、一次 KDA operator 和一次 routed MoE 调用。页错误用 `getrusage(RUSAGE_SELF).ru_minflt` 在目标阶段前后采样；它是**整个 server 进程**在这段时间内的计数，不是线程独占硬件计数。

[可复算汇总](results/scale_audit_summary.json)、[默认 trace](scale_audit_evidence/scale_audit_20261129T105435Z/load_0/layer_trace.jsonl)、[内存保留 trace 1](scale_audit_evidence/scale_audit_20261129T104838Z/load_0/layer_trace.jsonl)、[内存保留 trace 2](scale_audit_evidence/scale_audit_20261129T105137Z/load_0/layer_trace.jsonl)。采样器：[run_scale_audit.py](run_scale_audit.py)、[额外插桩](scale_audit_plugin/profile_runtime.py)、[汇总脚本](analyze_scale_audit.py)。

## 逐步骤与计算原理对照

表中是目标层单次 prefill 的**中位毫秒数**，三元组依次为 1024 / 2048 / 4096 tokens。默认列来自干净的 1 次模型加载；保留列合并 2 次独立加载。不同阶段各自取中位数，不要求相加得到完整层中位数。

| 阶段 | 预期随长度的变化 | 默认 allocator ms | 内存保留对照 ms | 判定 |
| --- | --- | --- | --- | --- |
| 输入投影：AMX fused GEMM + f/g `torch.bmm` | 固定权重，计算量近似正比于 T | 2.33 / 13.37 / 44.17 | 2.50 / 4.00 / 6.73 | 默认 2K 起异常；对照后大致线性 |
| 短卷积，宽度 4，含 SiLU | 固定通道与卷积宽度，约 O(T) | 0.93 / 4.16 / 8.30 | 0.95 / 1.44 / 2.63 | 默认 1K→2K 4.5× 不符合计算量；对照后合理 |
| gate / beta | 逐元素；复用 FP32 工作区 | 0.36 / 0.57 / 1.25 | 0.32 / 0.50 / 1.16 | 基本合理 |
| recurrence core，64-token chunk | H、D、chunk 固定，约 O(T) | 3.78 / 6.33 / 15.54 | 3.55 / 6.46 / 14.29 | 大致合理；对照没有实质加速 core |
| gated RMSNorm | 逐元素与每 head 归约，约 O(T) | 0.72 / 0.92 / 4.35 | 0.65 / 0.72 / 1.74 | 默认 4K 出现异常跃升 |
| operator 时钟减去五个 C++ 阶段 | 应只是少量调用、计时与对象生命周期成本 | 0.04 / 2.43 / 8.10 | 0.04 / 0.04 / 0.06 | 默认长序列明显是实现开销，不能算作 recurrence |
| 输出投影 AMX GEMM | 计算量约 O(T)，大 M 利于吞吐 | 0.96 / 1.91 / 2.65 | 0.95 / 1.99 / 2.35 | 未见同类断崖，基本合理 |
| routed MoE | 取决于每 expert 的 padded token blocks，不严格正比于 T | 8.65 / 12.91 / 19.71 | 8.51 / 12.80 / 18.92 | 合理的次线性增长；对照影响很小 |
| shared expert 与 MoE 外围 | 大体 O(T)，含分配与输出 | 1.57 / 2.24 / 10.60 | 1.50 / 2.25 / 3.31 | 默认 4K 明显异常，主要出现在 shared expert |
| 完整层其余时钟 | 边界 norm/残差/调用余量，通常应较小 | 0.56 / 3.61 / 13.39 | 0.51 / 0.61 / 0.80 | 默认长序列异常；主要是 attention 内未单列的余量 |
| 完整 layer | 上述步骤合计 | 19.76 / 47.96 / 129.44 | 19.39 / 30.84 / 52.16 | 默认长序列包含显著 allocator 成本 |

输入投影的 fused 主 GEMM 在同一默认进程的 1536 tokens 竟为 **33.13 ms**，到 2048 tokens 却降为 **12.28 ms**；这种非单调变化不能由随 T 增加的 FLOPs 解释。3072 tokens 时默认 f/g `torch.bmm` 约 **14.81 ms**，内存保留时 **0.52 ms**。短卷积在 1K、1.5K、2K 的 C++ 代码路径和 `token_grain=1` 相同，跳变也不是显式算法分支。

MoE 的 128→256 tokens **8.37→5.89 ms** 下降则有不同原因：A3B 有 256 个 routed expert、每 token 选 8 个，源码以 `avg_M = T×8/256` 选择 GEMM。128 tokens 时 `avg_M=4` 走 tiny GEMM；256 tokens 时 `avg_M=8`，满足 BF16 `can_use_brgemm(M>4)`，切到 AMX BRGEMM。实测按 32 行补齐后的 expert 行数仅从 **6208→6784**，增约 9%，同时 AMX 路径更高效；所以 token 翻倍而 routed MoE 时间下降是可解释的。1K、2K、4K 的补齐行数为 **12096、20512、37184**，与其后次线性的耗时增长一致。

## 页错误与控制实验

| 输入 tokens | 默认：投影 minor faults | 默认：KDA operator faults | 默认：MoE faults | 保留对照：目标层 faults |
| ---: | ---: | ---: | ---: | ---: |
| 1024 | 0 | 0 | 0 | 0 |
| 1536 | 40,994 | 9,217 | 0 | 0 |
| 2048 | 26,926 | 12,289 | 0 | 0 |
| 3072 | 81,071 | 27,633 | 0 | 0 |
| 4096 | 106,620 | 40,963 | 27,218 | 0 |

短卷积输出为 `[T, 12288]` BF16：1536 tokens 时 **36 MiB = 9216 个 4 KiB 页**，2048 tokens 时 **48 MiB = 12288 页**。默认进程中 KDA operator 分别出现约 9217 和 12289 次 faults，几乎逐页对应；其 C++ prepare 阶段仍只有约 0.01 ms。投影 fused GEMM 自身在 1536、2048 tokens 分别记录约 40,994、26,926 次 faults；3072 tokens 后 f/g BMM 也开始大量 fault。长序列的 `operator residual` 和 attention 内余量随对照分别缩回约 **0.04–0.06 ms** 与 **0.13–0.18 ms**，与大张量创建后首次触页及函数退出时的内存回收相符。

形状匹配的隔离微基准分别试过只提高 `MALLOC_MMAP_THRESHOLD_`、只提高 `MALLOC_TRIM_THRESHOLD_` 以及同时提高两者；前两者仍有大量 faults，同时设置后 1K、2K、4K 的投影 faults 都为零。完整 serving 路径仅验证了**同时设置两者**，不能把收益单独归因给其中一个环境变量。

## 七指标口径下的诊断对照

单位 ms。默认列只有 1 次干净诊断加载，保留列有 2 次；它们是不同进程的描述性时钟，**不是正式配对加速比**。1K 的完整层约 19.76 / 19.39 ms，基本不变；长序列差异远超同实现 A/A 波动。由于只输出 1 token，没有后续 decode forward。

| 指标 | 2K 默认 | 2K 保留 | 4K 默认 | 4K 保留 |
| --- | ---: | ---: | ---: | ---: |
| prefill-kernel（recurrence） | 6.33 | 6.46 | 15.54 | 14.29 |
| prefill-KDA-layer | 47.96 | 30.84 | 129.44 | 52.16 |
| e2e-prefill（TTFT） | 1339.21 | 743.56 | 2952.21 | 1266.79 |
| decode-kernel | N/A | N/A | N/A | N/A |
| decode-KDA-layer | N/A | N/A | N/A | N/A |
| e2e-decode | N/A | N/A | N/A | N/A |
| e2e-total | 1339.31 | 743.66 | 2952.31 | 1266.88 |

第二次独立保留加载的完整层中位数为 2K **30.91 ms**、4K **50.95 ms**；第一次为 **30.74 / 53.50 ms**，目标层各长度的 faults 均为零。所有对照输出 ID 相同。recurrence 的完整层占比在默认进程为 **1K 19.5%、2K 13.2%、4K 12.2%**，在保留对照为 **18.2%、20.9%、28.4%**。

## 对 baseline 与后续设计的含义

当前默认 allocator 的长序列 profile 包含**大张量生命周期与进程分配器造成的工程瓶颈**。它不应被包装为 GPU kernel 移植后 AMX recurrence 的固有低效，也不属于 KDA core 的学术 redesign contribution。全局 malloc 参数仅用于诊断。后续已在 [有界预分配与逐层复用实现](../allocator_reuse_20261129/ALLOCATOR_REUSE_REPORT.md)中修复这一工程瓶颈：模型 forward 前预留并触页大块缓冲，2K/4K 正式样本的目标层缺页近零，layer 与 e2e 时钟接近本报告的内存保留诊断。并发请求下的容量与时延仍需单独验证。
