# 小型 KDA 模型的 AMX CPU 单层结果（2026-11-29 修订）

## 重要修订

先前的 Ling-3.0-tiny-fp8 单层约 **10.7 秒**、KDA operator 约 **5.7 秒**的数字**无效**：服务进程在 model forward 开始前就发生 CPU 线程绑定异常。64 线程配置中，只有 32 个不同 CPU 有固定线程，66 个线程集中在 CPU 8。同进程约 200 万元素的 FP32 sigmoid 因此稳定耗时约 264 ms。仅在第一次目标 prefill forward 前重新绑定 CPU 线程，保持模型、FP8 权重和 kernel 路径不变，64 个 CPU 都有固定工作线程；预热后 Ling layer 1 的中位延迟为 **32.87 ms**。旧 Ling 的阶段占比不能用于性能归因。

K3 small 的旧采样尚未做同样的线程亲和性核验，其绝对延迟和阶段占比也暂不用于横向结论。原始记录保留，待复核。

## 模型与测量范围

| 模型 | 性质 | 本次目标层 |
| --- | --- | --- |
| [Kimi-K3-4.6B-A4.5B-small](https://huggingface.co/inference-optimization/Kimi-K3-4.6B-A4.5B-small) | 第三方随机初始化、玩具语料训练的开发模型；适合 K3 大维度回归，不代表有意义的文本生成 | layer 0，hidden 7168、96 heads、短卷积宽度 4；旧 profile 待线程核验 |
| [Ling-3.0-tiny-fp8](https://huggingface.co/inclusionAI/Ling-3.0-tiny-fp8) | 官方真实模型，MIT 许可；24 层中 18 层 KDA，FP8 checkpoint 约 8.41 GB | layer 1，hidden 1536、16 heads、短卷积宽度 4，KDA + MoE |

Ling 固定 revision `2eaebc694fb57008b7a865d144dd3d5c8f943ed9`；32 个 FP8 权重分片已按发布方 SHA256 校验。服务加载原模型前 4 层的真实权重，保留 `layer_group_size=4`，目标 layer 1 的前驱与边界配置和完整模型一致。此次是 **4 层前缀中的单层 prefill profile**，不是完整 24 层端到端 inference。

实验在 AMX server 的 `amx-a3b-bench` Docker 中运行，SGLang 0.5.22、PyTorch 2.14.0+cpu，64 个 CPU core，1024 个自然文本 token，关闭 radix cache。正式结果使用 2 次预热、6 次计时。输出 token ID 在六次计时中一致。线程重新绑定仅在首次目标 prefill forward 前执行一次；该操作位于单层计时之外。

## 七组指标

`prefill-kernel` 为 input projection 后、output projection 前的完整 KDA C++ operator（短卷积、gate/beta、递推 core、gated RMSNorm）。`prefill-KDA-layer` 包括投影和 MoE 的完整 decoder layer。下表为 Ling 六次正式样本的中位数，括号为最小值–最大值。

| 指标 | Ling FP8 layer 1 |
| --- | ---: |
| prefill-kernel | **3.61 ms**（3.03–3.77） |
| prefill-KDA-layer | **32.87 ms**（32.20–63.05） |
| e2e-prefill | 未测 |
| decode-kernel | 未测 |
| decode-KDA-layer | 未测 |
| e2e-decode | 未测 |
| e2e-total | 未测 |

第六次单层样本为 63.05 ms，主要是 routed MoE 从通常约 21.4–21.9 ms 升到 41.81 ms，另有 MoE 其他开销升到 11.55 ms；KDA operator 在该样本仍为 3.03 ms。当前没有完整模型端到端加速比或对照 kernel 加速比。

### Ling 单层阶段

阶段数值为六次样本各自的中位数。百分比用单层中位数 32.87 ms 作分母；各项分别取中位数，因此相加可能与单层中位数略有差别。

| 阶段 | 中位耗时 | 约占单层 |
| --- | ---: | ---: |
| 输入归一化 | 0.060 ms | 0.2% |
| KDA 输入投影 | 1.14 ms | 3.5% |
| **KDA C++ operator** | **3.61 ms** | **11.0%** |
| KDA 输出投影 | 4.22 ms | 12.8% |
| FFN 前归一化 | 0.059 ms | 0.2% |
| MoE shared expert | 0.755 ms | 2.3% |
| MoE router + top-k | 0.476 ms | 1.4% |
| **MoE routed experts** | **21.79 ms** | **66.3%** |
| MoE 其他及层内边界 | 约 0.75 ms | 约 2.3% |

MoE 整体中位数为 **23.22 ms**，约占单层 **70.6%**。KDA 内部短卷积、gate/beta、递推和 gated RMSNorm 的中位数分别为 **0.510、0.247、2.214、0.568 ms**。先前 gate/beta 约 1.29 秒和 gated RMSNorm 约 2.31 秒的结果是线程异常下的测量值。

## 为什么 Ling 的 MoE 占比仍接近 A3B

两次采样均为 1024-token prefill、64 核和 6 次正式重复，但模型、输入和采样日期不同；下表用于定位现象，不能作为配对模型性能实验。

| 单层指标 | A3B，BF16 MoE | Ling，FP8 MoE |
| --- | ---: | ---: |
| hidden / expert intermediate / 专家数 / top-k | 2304 / 1024 / 256 / 8 | 1536 / 512 / 128 / 8 |
| 专家权重存储量（w13 + w2） | 3.375 GiB | 0.281 GiB |
| 完整层中位延迟 | 32.00 ms | 32.87 ms |
| MoE 中位延迟 | 21.88 ms | 23.22 ms |
| MoE / 完整层 | 68.4% | 70.6% |
| KDA operator 中位延迟 | 5.62 ms | 3.61 ms |

Ling 的专家权重文件更小，但在这台机器上 **FP8 是权重格式，不是 AMX 执行格式**。按 Ling 层的相同形状（M=1024、K=1536、N=512、128 experts、top-k=8）、相同均衡 routing 和相同数值权重，分别预打包 BF16/FP8 权重，再直接调用 SGLang `fused_experts_cpu`：3 次预热后的 10 次调用中位数是 **BF16 15.78 ms、FP8_W8A16 26.72 ms**。FP8 权重字节数减半，但该 FP8 CPU 路径的延迟是 BF16 路径的 **1.69 倍**；合成输出完全一致。这个微基准表明当前 FP8 路径的额外工作足以抵消存储收益。它不等同于真实 Ling 权重和真实 routing 下的可获得加速比。

CPU 源码中，BF16 路径直接消费预打包权重；FP8 路径按 expert tile 解包、缩放至 BF16，额外使用 `B_tmp` 和中间输出，并单独执行 SiLU×gate。Ling routed MoE 的真实耗时约 21.79 ms，所以 MoE 的绝对耗时与 A3B 接近；两模型完整层又都约 32 ms，占比自然也接近。

## DeepSeek-V3 的 load-time pack 与当前 CPU MoE

SGLang `DeepseekV2MoE`（用于 DeepSeek-V3）把量化配置传给通用 `FusedMoE`；FP8 配置选择通用 `Fp8MoEMethod`。在本版 SGLang 的 Intel AMX CPU 路径，`Fp8MoEMethod.process_weights_after_loading_block_quant` 调用 `_amx_process_weight_after_loading`，其中 `convert_weight_packed` **在模型加载时**把 FP8 权重重排为 VNNI 布局。Ling 也走同一个 CPU 量化方法。这一步不把权重和 block scale 预先合成为 BF16；Ling 服务内目标层加载后的专家权重仍为 `torch.float8_e4m3fn`。

每次 CPU forward 调用 `fused_experts_cpu(FP8_W8A16)`。C++ `moe_fp8.cpp` 对每个需要的 expert tile 调用 `gemm_fp8.cpp` 的 FP8 `brgemm`；其中 `unpack_B` 把 FP8 权重转成 BF16 临时 tile、按 128 元素的 K block scale 逐元素乘并舍入到 BF16，随后调用 BF16 `brgemm`。代码按同一线程工作块复用解包 tile，但下一次 MoE 调用仍需再解包。FP8 路径还保留额外中间激活缓冲及一次独立的 SiLU×gate pass。CUDA 上的 DeepSeek-V3 FP8 GEMM 路径是另一种后端，不能用其 load-time pack 推断 CPU forward 也直接以 FP8 计算。

这里应将「应用 scale 的浮点乘法」与「运行时 FP8→BF16 解包、缓冲读写和算法路径」分开。上述同形状微基准的 26.72–15.78≈10.93 ms 是**整条 FP8 CPU 路径相对 BF16 路径的差额**，并未单独测出 scale 乘法的耗时；不能把差额记成 scale 的成本。预先将权重完全反量化为 BF16 可省掉 forward 解包，但专家权重常驻量会由约 288 MiB 增至约 576 MiB；这需要按实际缓存与内存带宽做配对评估。

### 临时缓冲的申请、释放是不是主因

**不是。** 为核对这一点，又在相同的 Ling layer 1 MoE 形状（64 核、1024 tokens、128 experts、top-k 8）上运行一组预打包权重的合成对照：3 次预热、10 次正式调用，FP8_W8A16 中位 **25.81 ms**，BF16 中位 **15.21 ms**，差 **10.60 ms**。两路径数值输出完全相同。与上节的首次对照是两组独立运行，绝对数值有正常波动；两组都显示约 10–11 ms 的 FP8 路径额外延迟。此对照仍不是用真实 Ling 权重和真实 routing 测得的可获得收益。

PyTorch CPU profiler 对 3 次 FP8 调用记录 6 次 `aten::empty`（合计 **43 μs**）和 3 次输出 `aten::empty_like`（合计 **393 μs**）。两项合计约 **0.15 ms/调用**，其中 `empty_like` 是输出张量，并非 FP8 特有的工作区；因此这还是一个偏宽的分配开销口径。源码在每次调用中为 FP8 路径申请约 **78.5 MiB** 工作区，BF16 路径约 **38.5 MiB**；分配量较大不等于申请 API 耗时较大。单独反复申请、释放同等大小的空缓冲，FP8 尺寸的中位数分别为 **0.0035 ms** 和 **0.0052 ms**。这个探针只测申请与释放，不触碰缓冲页，不能推断实际读写成本。

FP8 路径仍需在 forward 中按 expert tile 将 FP8 权重解包、应用 block scale 并写入 BF16 `B_tmp`，随后 BF16 GEMM 读取它；还多出约 **16 MiB** 的中间激活空间和独立的 SiLU×gate 阶段。上述操作及缓冲读写是约 10.60 ms 差额的候选来源，但本实验**未将各项单独定量**。因此结论是申请/释放并非 Ling MoE 慢的主因，不能进一步把全部差额指认为 scale 或解包计算。

## FP8 归因

- KDA operator 的 mixed QKV、raw gate、beta、norm gate 输入均为 **BF16**；短卷积权重、`A_log`、`dt_bias`、递推状态使用局部 **FP32**。gate/beta 和 gated RMSNorm 阶段没有执行 FP8 GEMM。Ling 的 KDA 数值路径在这一点上与 A3B 的 BF16 加局部 FP32 路径相同。
- Ling 的部分 input/output projection 权重以及 MoE 专家权重是 FP8 checkpoint。这台 Xeon 6982P-C 的运行环境报告 `amx_bf16` 和 `amx_int8`，没有报告 `amx_fp8`；当前 SGLang CPU MoE 也没有执行原生 FP8 矩阵指令。它使用 `Fp8MoEMethod → fused_experts_cpu(FP8_W8A16)`；W8A16 表示权重 FP8、激活 BF16，当前实现并非双 FP8 输入的 GEMM。C++ kernel 按块把 FP8 权重解包，并应用 checkpoint 的 block scale，写入 BF16 临时缓冲，再进行 AMX BF16 计算。即使未来硬件能直接乘 FP8，block scale 仍需在数学上应用，只是可以换一种融合方式。这是 FP8 模型相对于 A3B BF16 路径的真实额外适配。
- 在独立 64 核探针中，BF16 GEMM 和 `fp8_scaled_mm_cpu` 均没有破坏线程绑定，FP32 sigmoid 稳定约 0.04–0.05 ms。Ling 服务内旧采样的同一 sigmoid 约 264 ms。服务中重新绑定线程后它也恢复到约 0.04–0.06 ms，旧单层约 10.76 秒降到预热后的 32.87 ms。因此**旧 gate/norm/MoE 秒级开销的主因是服务线程绑定，不是 FP8 算术本身**。线程为何在 SGLang 初始化后只覆盖 32 个 CPU，尚未定位到具体调用点。
- 修复线程绑定后，routed MoE 仍是最大项（约 21.79 ms）。本层有 128 个专家、每 token 路由 8 个；两组 FP8 专家权重合计约 **288 MiB**。当前 FP8 MoE 实现会动态解包和缩放权重；按本层 `M=1024、topk=8、K=1536、N=512、64 threads`，其 C++ `buffer2` 申请量约 **78.5 MiB/调用**。专家 GEMM、权重流量、解包和临时缓冲共同构成候选成本，**不能把 21.79 ms 全部归因于 FP8 解包**。同形状合成对照已表明 FP8 路径更慢；精确量化真实 Ling 请求的权重格式成本仍需真实权重、真实 routing 的配对实验。

## 作为端到端模型的价值

Ling 是比 K3 small 更合适的第二个真实端到端候选：它有官方真实权重、18 个 KDA 层、MoE 和 FP8 部署约束。完整 24 层的输出质量、e2e-prefill、e2e-decode、e2e-total 与内存峰值尚未在 AMX 机器上测量。端到端实验应使用同一线程绑定口径，分别报告 KDA operator、完整层和全模型收益，并把 FP8 MoE 的影响作为独立项分析。

## 原始记录与复现

- 修正后 2 次预热、6 次采样：[status](results/ling_fp8_layer1_20261129T085448Z/status.json)、[trace](results/ling_fp8_layer1_20261129T085448Z/layer_trace.jsonl)、[summary](results/ling_summary_rebound.json)。
- 不重新绑定的诊断：[status](results/ling_fp8_layer1_20261129T085042Z/status.json)、[trace](results/ling_fp8_layer1_20261129T085042Z/layer_trace.jsonl)；重新绑定、尚未充分预热的单次诊断：[status](results/ling_fp8_layer1_20261129T085250Z/status.json)、[trace](results/ling_fp8_layer1_20261129T085250Z/layer_trace.jsonl)。
- 旧的无效 Ling profile：[status](results/ling_fp8_layer1_20261129T082215Z/status.json)、[trace](results/ling_fp8_layer1_20261129T082215Z/layer_trace.jsonl)。K3 旧 profile：[status](results/k3_small_layer0_20261129T083147Z/status.json)。
- MoE 对照：[A3B 1024-token 原始 trace](results/a3b_prefill_layer_profile_20261128T111619Z/layer_trace.jsonl)、[首次同形状 FP8/BF16 对照](results/ling_moe_fp8_bf16_matched_20261129.json)、[含申请耗时的第二次对照](results/ling_moe_allocation_profile_20261129.json)、[微基准代码](benchmark_ling_moe_precision.py)。
- 代码与独立对照：[Ling 采样器](run_ling_layer.py)、[线程诊断探针](probe_thread_binding.py)、[BF16/FP8 GEMM 探针结果](results/thread_probe_bf16_fp8_64cores.json)、[运行时插桩](ling_profile_runtime.py)、[汇总脚本](summarize_status.py)。采样器现在默认启用一次性线程重新绑定，可设置 `AMX_LING_REBIND=0` 重现旧问题。结果 `085448Z` 使用等效的显式 `AMX_LING_REBIND=1`。
- 模型来源与校验：[Ling receipt](results/ling_weights_receipt.json)、[模型卡快照](evidence/ling_tiny_fp8_README.md)。
