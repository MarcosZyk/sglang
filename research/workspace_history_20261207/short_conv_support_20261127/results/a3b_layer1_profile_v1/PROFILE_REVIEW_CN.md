# 最新短卷积下的 A3B layer 1 耗时拆分

**负载与方法。**复用冻结的 `M_B4_equal`：4 个请求各 1,286 个输入 token、各生成 128 个 token。由于 prefill 上限为 4,096 token，一组请求实际有 2 次 prefill forward（4096+1048 token）和 127 次 decode forward（每次 4 token）。两臂共享 FP32 权重的直接 W4 prefill 卷积和真实 `[slots,C,3]` 状态上的 v5 decode 卷积。一个 Docker 模型进程在相同形状预热后做 3 轮交错的 reference A / AMX core / reference B 插桩；3/3 轮的实际 forward 几何一致。每次 forward 的 20 个 KDA 层均命中指定卷积后端，没有回退。

下表是**单个 layer 1 在完整请求组内的累计 wall-clock**；同组内阶段互斥，表项相加等于整层。它是带插桩的组成诊断，不替代正式无分项插桩的七指标结果。

`RadixLinearAttention.forward` 是 KDA **backend graph** 边界，仅含短卷积、KDA 准备、recurrence core、backend residual。输入投影在它之前，输出 gated norm/投影在它之后；两者都属于 `KimiDeltaAttention.forward`。MoE 属于 decoder layer 的 FFN。这里的 backend residual 包括状态/输出衔接、view、元数据和未单独包裹的开销，不能称为纯状态写回。更完整的执行路径核对见 `../../GRAPH_KERNEL_AUDIT_20261127.md`。

## 同负载的正式七指标

以下是三次独立模型加载、**无分项插桩**的同一 `M_B4_equal` 负载主结果。毫秒列是跨进程中位数；比值是每进程 reference A/B 均值对 candidate 的配对比值再取 GM，不能直接由展示毫秒相除得到。它与下方一进程插桩拆分属于不同实验，不拼接毫秒数。

| 指标 | baseline ms | candidate ms | 配对 GM | 三进程范围 |
|---|---:|---:|---:|---:|
| prefill-kernel | 19.72 | 8.12 | 2.219× | 1.887–2.474× |
| prefill-KDA-layer | 267.08 | 264.69 | 1.028× | 1.009–1.064× |
| e2e-prefill | 5804.21 | 6027.71 | 0.985× | 0.943–1.053× |
| decode-kernel | 10.34 | 8.99 | 1.173× | 1.093–1.217× |
| decode-KDA-layer | 350.04 | 321.08 | 1.089× | 1.077–1.097× |
| e2e-decode | 10298.99 | 8796.45 | 1.139× | 1.079–1.185× |
| e2e-total | 15956.06 | 14824.15 | 1.078× | 1.070–1.088× |

## Prefill：2 次 forward

| 阶段 | 基线 ms | 基线占 layer 比例 | AMX core 臂 ms |
|---|---:|---:|---:|
| QKV/β/门控输入投影 | 67.90 | 20.7% | 66.06 |
| **短卷积** | **51.43** | **15.7%** | **51.15** |
| **KDA 输入准备** | **41.18** | **12.6%** | **44.29** |
| **KDA recurrence core** | **19.68** | **6.0%** | **10.90** |
| **Backend residual** | **11.18** | **3.4%** | **12.08** |
| 输出 gated norm 与输出投影 | 10.21 | 3.1% | 13.55 |
| Attention module 其余 | 17.91 | 5.5% | 17.74 |
| MoE 全部 | 107.21 | 32.7% | 105.43 |
| norm/residual 边界及其余 | 1.10 | 0.3% | 1.08 |
| **Layer 1** | **327.79** | **100%** | **322.28** |

四个加粗的 graph 分项合为 123.47→118.43 ms，三轮配对 GM 为 1.043×。Core 自身减少 8.77 ms，但 preparation 与 backend residual 合计增加约 4.01 ms。输出 norm/投影又增加约 3.34 ms，不过它们在 backend graph 外。整层减少 5.51 ms，插桩配对 GM 为 1.017×；reference A/B 的 graph 差异为 1.64%–4.29%，整层差异为 0.8%–3.9%，这次小幅 graph/整层增益的精度有限。正式**无分项插桩**的同负载 prefill-KDA-layer 为 1.028×。

## Decode：127 次 forward 累计

| 阶段 | 基线 ms | 基线占 layer 比例 | AMX core 臂 ms |
|---|---:|---:|---:|
| QKV/β/门控输入投影 | 64.40 | 17.9% | 63.02 |
| **短卷积** | **21.72** | **6.0%** | **22.45** |
| **KDA 输入准备** | **17.57** | **4.9%** | **17.22** |
| **KDA recurrence core** | **10.48** | **2.9%** | **9.01** |
| **Backend residual** | **13.86** | **3.8%** | **13.85** |
| 输出 gated norm 与输出投影 | 36.99 | 10.3% | 40.30 |
| Attention module 其余 | 6.32 | 1.8% | 6.31 |
| MoE 全部 | 166.52 | 46.2% | 134.38 |
| norm/residual 边界及其余 | 22.62 | 6.3% | 21.78 |
| **Layer 1** | **360.47** | **100%** | **328.32** |

四个 graph 分项合为 63.63→62.53 ms，三轮配对 GM 为 1.017×。Attention module（含输入/输出投影）为 171.34→172.15 ms，配对 GM 为 0.995×。插桩整层 GM 为 1.098×，但整层减少的 32.15 ms 中，MoE 全部约差 32.14 ms，其中 routed experts 一项约差 30.07 ms；core 只节省 1.47 ms。因此**不能把 decode-layer 的约 1.10× 归因于 core 或 backend graph**。正式无分项插桩的同负载 decode-KDA-layer 为 1.089×。

Reference A/B 的 12/12 个请求输出序列一致；AMX core 臂只有 6/12 个请求与 reference 完全一致，且 3 轮都没有四个请求全部一致。forward 几何虽相同，生成内容及后续 MoE 路径可能不同。profile 显示耗时差异集中于 routed experts，但未记录专家 ID，不能断言差异完全由路由选择造成。

## 复查与边界

- 三轮的 baseline A/B decode 整层时钟差异为 1.0%–2.1%；MoE routed experts 在三轮均较 AMX core 臂慢约 26.7–35.5 ms。
- 最新卷积在每个请求组每臂命中 40 次直接 prefill、2,540 次 v5 decode（20 个 KDA 层 × 2/127 次 forward）；卷积计时两臂接近。
- 这是 Python 嵌套 wall-clock 插桩，残差项包含未包裹操作与少量插桩开销。正式性能数值仍应引用 `a3b_common_conv_warm_v4` 无分项插桩 campaign；没有单独的 PMU 硬件计数结论。
- 完整逐阶段表见 `SUMMARY.md`，每轮与机器可读数据见 `analysis.json`、`breakdown.csv`，逐 forward 记录见 `profile.jsonl` 和 `geometry.jsonl`。
