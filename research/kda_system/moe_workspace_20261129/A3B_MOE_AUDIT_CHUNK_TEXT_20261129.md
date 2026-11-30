# A3B MoE 临时空间、L2 分块与文本生成验证（2026-11-29）

## 结论

当前 BF16 routed MoE 的两块大型临时缓冲已经在模型构造时预留、触页，并由各层串行复用。按实际 A3B 路径审计，没有发现另一块值得同法处理的反复申请/释放的大缓冲。保留每次生成的输出张量；它是下一步计算的有效输出，不是 scratch。

在真实 A3B layer 1 的 1024 与 4096 token prefill 上扫描 GEMM1/GEMM2 的 N-block chunk：SGLang 的默认 L2 分块在测量噪声内与最佳候选打平。缩到 1–2 blocks 更慢。因此没有把本轮实验参数写入正式 serving 路径。

A3B 用当前 KDA CPU baseline 与 MoE workspace 候选运行 3 组中英文流式 chat。baseline/candidate 文本逐字一致，内容通顺，正常以 stop 结束；最长一组生成 55 个流式文本 chunk。

## 1. 临时空间审计

审计路径为真实 A3B BF16、UNQUANT、VNNI packed 权重、64 线程、top-k=8；读取了 SGLang 0.5.22 的 `moe.cpp`、`topk.cpp` 与 `UnquantizedFusedMoEMethod.forward_cpu`，并核对了真实 layer 1 的运行时 dtype 和形状。

| 对象 | 1024 token | 4096 token | 当前处理 |
| --- | ---: | ---: | --- |
| routed MoE int32 索引 scratch | 133 KiB | 235 KiB | 模型构造时预留并复用 |
| routed MoE int8 数据 scratch | 61.5 MiB | 217.5 MiB | 模型构造时预留并复用、提前触页 |
| routed MoE BF16 输出 | 4.5 MiB | 18 MiB | 每次产生真实输出；保留独立存储 |
| top-k FP32 权重 + int32 ID 输出 | 64 KiB | 256 KiB | routing op 的两个实际输出 |

原 `fused_experts_cpu` 的显式 tensor 分配是输出、索引区、数据区三处。工作区版本只让后两处复用。排序的 `total_cnts`、`cumsums`、`offsets` 等都切在同一索引区；两轮 GEMM 的 intermediate cache、线程私有 A/C tile 都切在同一数据区。BF16 路径的 `is_vnni=True`、top-k ID 为 int32、top-k 权重为 FP32，所以权重重排及 `to(int32/float32)` 在这条路径不产生新数据缓冲。`apply_router_weight_on_input` 为默认 false，不触发额外输入乘法与 `ones_like`。

`brgemm_release()` 在两轮并行 GEMM 后调用，属于计算库状态释放，包含在 GEMM 分段时钟里；它不是这两块 tensor 的申请/销毁。仅凭当前实验不能把库内部的所有小型分配逐一排除，但已有分段测量中，复用版 GEMM1+GEMM2 占 C++ wrapper **97.2%**，其余所有索引、准备、归并和调度合计约 **0.24 ms**。routing top-k 整步约 **0.125 ms**，因此即使消除其小输出分配，潜在收益上限也低于这一步总时间。目前没有证据支持改动输出所有权或 top-k 接口。

## 2. expert N-block chunk 与 cache

CPU 每核 L1d 为 **48 KiB**、L2 为 **2 MiB**。当前 `BLOCK_N=32`、BF16；GEMM1 每个 N-block 的 gate/up 权重对约 **288 KiB**，GEMM2 一个 N-block 约 **64 KiB**。单个 block 已超过 L1d，调整 block 数无法让它进入 L1；该参数调的是 L2 工作集。SGLang `get_cache_blocks` 用 L2 的 50% 容量，默认 GEMM1 **3 blocks**（约 864 KiB）、GEMM2 **16 blocks**（约 1 MiB）。

在独立的 C++ 诊断 clone 中，0 保持原 `get_cache_blocks`，其它整数只替换两轮 `loop_2d` 的 N-block 分组；权重、AMX GEMM、并行划分、scratch 与算术未变。实验在同一次 A3B serving 模型加载内截取真实 layer 1 输入：1024 token 时 207 个不同 expert，4096 token 时 212 个。先让全部单项候选输出与当前 workspace op **BF16 逐位一致**；之后做 12 轮随机顺序扫描、20 轮默认前后夹候选的配对复测。全部在共享 CPU、64 物理核上运行。

| prefill 输入 | 默认 `(0,0)` op wall 中位数 | 最佳组合复测 | 配对加速比中位数 | 配对 p25–p75 | 胜出轮数 |
| --- | ---: | --- | ---: | ---: | ---: |
| 1024 token | 7.390 ms | `(3,32)` | **1.000×** | 0.995–1.005× | 10/20 |
| 4096 token | 17.787 ms | `(4,12)` | **1.000×** | 0.993–1.011× | 9/20 |

`(3,16)` 显式复现默认参数也没有系统差异，说明 0 分支的基准一致。1024 token 下 stage1 设为 1 block，op 中位数从约 7.40 增至 **8.31 ms**；4096 token 下从约 18.06 增至 **21.14 ms**。stage2 的 2-block 选项同样较慢。当前默认 3/16 已在合理 L2 区间，扫描未发现稳定的配置收益；正式代码保留默认值。上述微基准重复使用同一层输入，不能直接外推为 E2E 收益，因此没有对等价或更慢的候选另做 serving A/B。

## 3. 端到端文本正确性

在一个真实 SGLang A3B 服务进程中，三组 chat prompt 各依次运行原 MoE baseline 与 workspace candidate；KDA 使用当前 GPU-flow CPU baseline。流式接口 `/v1/chat/completions`，temperature=0、最多 96 token。两种 MoE 路径在三组里内容**逐字一致**，均 `finish_reason=stop`：

| 测例 | 输出摘要 | 流式 chunk 数 | 最大相邻 chunk 间隔 |
| --- | --- | ---: | ---: |
| 中文解释快速排序 | 正确解释分治、基准划分与平均 `O(n log n)` | 55 | 84.6 / 84.4 ms（原版/候选） |
| 英文解释天空颜色 | 两句连贯解释短波散射 | 33 | 81.4 / 80.3 ms |
| 中文颜色定位 | “红色。” | 2 | 76.4 / 71.0 ms |

单次流式请求的时延仅用于检查生成过程，未当作性能配对实验。更强的逐层正确性仍以既有 shadow 实验为准：1024、1286、4096 token，26 层 × 3 请求，共 78 次真实 MoE 调用、156 次不同 scratch 填充值后的 BF16 完整输出逐位比较，全部相等。decode 继续调用原 SGLang MoE op；这次文本测试同时覆盖了完整 baseline 的 prefill 与 decode 生成功能。

## 七指标定位

当前正式数值沿用此前 1024-token、输出 1 token、三次模型加载的 A1–B–A2 配对实验。此次 chunk 扫描未改变 serving 参数，也不替代该实验：

| 指标 | 原 MoE | workspace MoE | 配对加速比 |
| --- | ---: | ---: | ---: |
| prefill-kernel（KDA recurrence） | 3.655 ms | 3.785 ms | 0.986× |
| prefill-KDA-layer | 38.309 ms | 23.111 ms | 1.640× |
| e2e-prefill | 937.078 ms | 629.195 ms | 1.516× |
| decode-kernel | N/A | N/A | 未采样 |
| decode-KDA-layer | N/A | N/A | 未采样 |
| e2e-decode | N/A | N/A | 单输出 token，不作 decode 性能结论 |
| e2e-total | 937.173 ms | 629.286 ms | 1.516× |

## 证据与复现

- [chunk sweep status](evidence/a3b_chunk_tune_20261129T020208Z/status.json)、[全部原始样本与逐位检查](evidence/a3b_chunk_tune_20261129T020208Z/chunk_trace.jsonl)、[生成的 C++ clone](evidence/a3b_chunk_tune_20261129T020208Z/moe.cpp)、[构建脚本](build_chunk_tune.py)、[serving probe](chunk_tune_plugin/probe_runtime.py)、[运行器](run_chunk_tune.py)。
- [文本生成 status 与逐条完整输出](evidence/a3b_text_20261129T015815Z_status.json)、[文本运行器](run_text_quality.py)。
- [三进程正式性能数据](A3B_KDA_LAYER_MOE_BREAKDOWN_20261129.md)、[逐层正确性与内存证据](A3B_MOE_CORRECTNESS_AND_MEMORY_20261129.md)。

实验镜像 digest 为 `sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`，模型 revision 为 `e1df551a447157d4658b573f9a695d57658590e9`。所有构建、serving 和测量均在 AMX server Docker 容器 `amx-a3b-bench` 内执行。
