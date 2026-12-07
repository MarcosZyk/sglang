# V6 GPU-flow baseline 与 AMX graph：首轮 8K 检查

## 版本与比较边界

修正后的 GPU-flow CPU baseline 已在 `research/amx-kda-cpu-20261130` 分支的提交 `5938e4cc27` 推送。此提交是后续比较的固定基线。

本轮 [A/B C++ operator](kda_graph_ab_v1.cpp) 在同一个 SGLang serving 进程中切换两条路径。baseline 使用 V6 的 C64 chunk prefix 与 GPU 顺序的 recurrent graph；AMX arm 使用冻结的 C32、mode 7、tune 447 和逐 token 激活 gate。两条路径共用 FP32 短卷积、输入/输出投影边界、输出 gated RMSNorm、MoE workspace 和 activation pool。gate 阶段是否生成 chunk prefix 是 graph 选择的必要部分；表中的 `prefill-kernel` 只计 recurrent core，完整 operator 的影响见内部 breakdown。

baseline V6 中的 gate/β 临时缓冲复用、GPU 分支对齐、FP32 短卷积适配，以及 MoE/pool 预留属于正确实现和基础工程，不计为 AMX redesign 的收益。AMX 设计点是按 request/head 流式推进 FP32 状态、用 AMX BF16 GEMM 处理状态接口、用 AVX-512 解三角修正、选择 chunk 与局部数据布局。当前代码没有启用 L1 行填充优化。

## 真实 A3B serving：七指标

模型为 `Kimi-Linear-48B-A3B-Instruct`。输入是 8192 token ID，SGLang 实际执行两次连续 4096-token EXTEND；每个请求只生成 1 token。下表中的 kernel 和 layer 为选定 KDA decoder layer 1 两次调用之和。64 个绑定 core，Docker `amx-a3b-bench`。每个正式 arm 前先跑一次同路径、同形状请求预热，再做 6 组 baseline→AMX→baseline 配对。所有正式请求输出 token ID 均为 288；选定层每次 forward 只调用一次统一 operator，MoE 走 AMX 候选工作区，activation pool 无 miss。

| 指标 | V6 baseline | AMX graph | 配对加速比 | 最大 A/A 偏差 |
|---|---:|---:|---:|---:|
| prefill-kernel | 28.68 ms | 14.19 ms | 1.975× | 15.29% |
| prefill-KDA-layer | 104.31 ms | 93.21 ms | 1.098× | 5.21% |
| e2e-prefill（TTFT） | 2920.75 ms | 2738.49 ms | 1.055× | 4.03% |
| decode-kernel | N/A | N/A | N/A | N/A |
| decode-KDA-layer | N/A | N/A | N/A | N/A |
| e2e-decode | N/A | N/A | N/A | N/A |
| e2e-total | 2920.88 ms | 2738.62 ms | 1.055× | 4.03% |

TTFT 包含首 token 采样；这一请求没有单独的 decode forward，故 decode 三项不能从它推算。耗时是 6 个配对请求的中位数，加速比是逐配对比值的几何平均，二者不要求相除后完全一致。

**结论门槛：**本项目既有的同路径 A/A 最大偏差门槛为 5%。本轮 e2e 两项通过，但逐 arm 预热协议目前只有一次独立模型加载；kernel 与 layer 未通过。故 1.975× 和 1.098× 只能作为方向性结果，不能作为正式收益引用。另三次无逐 arm 预热的完整进程也都出现 kernel A/A 超标；原始记录全部保留。主机同时运行多个高 CPU 占用进程；不能仅凭这一点给抖动定因。一次独立模型加载还因历史 DeepSpeed IPC 文件填满容器 8 GiB `/dev/shm` 而在测量前 Bus error，已记录并清理，不能算入性能样本。

选定层的内部中位数揭示 core 收益向外传递时的抵消项：

| 阶段，8K 请求中两次合计 | V6 | AMX | AMX − V6 |
|---|---:|---:|---:|
| recurrent core | 28.68 ms | 14.19 ms | −14.49 ms |
| 完整 KDA operator | 38.81 ms | 25.50 ms | −13.31 ms |
| gated RMSNorm | 2.78 ms | 4.17 ms | +1.38 ms |
| 输出投影 | 5.09 ms | 7.26 ms | +2.18 ms |
| MoE/FFN | 43.87 ms | 44.35 ms | +0.48 ms |
| 完整 decoder layer | 104.31 ms | 93.21 ms | −11.10 ms |

各行独立取中位数，差值不能直接求和。短卷积在两边都是约 5.22 ms。gated RMSNorm 与输出投影的稳定变慢值得单独复现和归因；目前不能把它们解释成 kernel 算法成本或确定的 NUMA/频率效应。MoE 的输入随 KDA 数值变化，路由分布也应检查。

数值检查覆盖 7 个用例，包括普通/safe gate、ragged、4096-token A3B 和 decode。baseline arm 与独立 V6 输出/状态逐位一致；AMX arm 对 V6 的输出 NRMS 最大 0.00499，状态 NRMS 最大 0.00037。真实 serving 的 1-token 输出一致不等于长文本正确性验证。

## core 设计点消融

为了匹配 serving 的 core 调用形状，取训练后 A3B layer 0 的真实 4096-token 数值 trace，按两次连续 4096-token core 调用推进同一 FP32 state。该实验只测数值 core；它不是完整模型 serving，也不是前述 layer 1。三个独立进程、每进程 11 个随机顺序窗口，每 arm 每窗口 3 次计时。输出缓冲按 serving 的 activation pool 提前分配并触页；所有计时窗口 pool miss 与 minor page fault 均为 0。所有配置对 V6 的输出 NRMS 不超过 0.00335、状态 NRMS 不超过 0.00393。

| AMX 配置或去除的设计点 | core 中位数 | 相对选定 C32 的耗时 |
|---|---:|---:|
| C32，全部选定优化 | 10.95 ms | 1.000× |
| C16 | 12.38 ms | 1.118× |
| C64 | 12.03 ms | 1.097× |
| C128 | 18.44 ms | 1.671× |
| C32，不直接生成 BF16 输入 | 11.19 ms | 1.013× |
| C32，不复用系数寄存器 | 11.47 ms | 1.040× |
| C32，不让修正行驻留 ZMM 寄存器 | 11.72 ms | 1.064× |

这里“相对选定 C32 的耗时”来自每个进程内的配对窗口，再对三个进程取几何平均。同一数值 trace 上，V6 core 的约 25.4 ms 与 C32 的约 10.95 ms 对应约 2.33× 配对加速比；该数字同样受下述 A/A 门槛限制，不能代替真实 serving 的 1.975×。C32 对 C16/C64/C128 的方向与 `a/C + b + cC` 的 chunk 模型一致：过小的 C 增加每块状态接口开销，过大的 C 增加 token-pair 系数和三角求解，并触及 L1 set 映射压力。FP32 单 head 状态为 64 KiB，完整阶段工作集主要落在 2 MiB L2；不能把 scratch 总容量直接当成 L1 miss 证据。直接生成 BF16 可避免一份 FP32 中间矩阵；行驻留求解减少当前修正行的反复 load/store。没有 PMU cache-miss 数据。

**消融门槛同样未通过：**GPU-flow A/A 最大偏差分别为 16.0%、16.9%、2.98%；AMX C32 A/A 最大偏差分别为 7.76%、24.04%、56.49%。表中 C32 对其他 C 的差距在三个进程的中位配对比值中方向一致，但这些数据尚不能支持正式逐点收益，尤其 1.3% 的直接 BF16 效果。单次 8K、未预留输出缓冲的早期消融每 arm 约有 4.9 万次 minor page fault，曾给出不同的配置顺序；它不用于本表的设计判断。

## 接下来的检查

1. 在主机竞争较低的时段复测同一冻结实现，要求 GPU-flow 和 AMX 两类 A/A 都通过既有 5% 门槛，再冻结各设计点收益。
2. 固定输出投影输入与 MoE 路由，分别检查 gated RMSNorm、输出投影的 1.38/2.18 ms 回退来自数据分布、并行团队还是缓冲页放置。只有归因后才能决定是否改 graph。
3. 另做多 token decode 与长文本正确性，填写七指标中的 decode 三项；本轮 1-token 请求不能提供这些数字。

原始材料：[7 用例验证](evidence/validation.json)、[真实 serving 逐请求汇总](evidence/a3b_8k_graph_ab_steady_20261130T023614Z/paired_summary.json)、[逐层 trace](evidence/a3b_8k_graph_ab_steady_20261130T023614Z/layer_trace.jsonl)、[带双 A/A 的 core 消融汇总](evidence/core_ablation_2x4k_pool_aa_20261130_v1/core_ablation_summary.json)、[共享内存清理收据](evidence/shm_cleanup_20261130T023248Z.json)。实验后 `amx-explore` 已恢复运行，`/dev/shm` 空闲约 8 GiB。
