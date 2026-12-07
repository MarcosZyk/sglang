# ICML 叙事与系统评估重组

本轮修改论文叙事、对比项组织和绘图，沿用已完成的原始实验；没有增加或改写 benchmark 观测。

## Abstract / Introduction

先解释 VLM 的基本执行路径：图像经过 vision tower/projector 变成 token，再进入语言 decoder；prefill 处理新加入的 token，decode 每次推进一个输出 token。接着介绍 hybrid recurrent attention 和 KDA 的矩阵状态、channelwise forgetting 与 delta correction。

在此背景上解释 AMX 的研究动机：CPU 核内有 BF16 tile 计算能力，但 host SIMD 仍需完成通道运算、转换和 packing。GPU chunk 数学可复用，其 tensor 接口的执行成本必须按 AMX 架构重新考虑。Chorus 提供 CPU 推理／资源聚合背景；不据此声称本机达到 H20 parity 或模型 SLO。

Research question 明确为：图像 token burst 下，如何联合组织 channelwise decay、AMX operand construction 和持久状态更新？贡献落在 reverse decay producer 直接生成 packed BF16 operands，以及 indexed FP32 canonical state accumulation；不是新的 attention 数学、通用 fusion 或 CPU dispatch 的首次实现。

## Evaluation 的五个问题

| 问题 | 计时范围 | 主候选 | 证据组织 |
|---|---|---|---|
| Q1：kernel 是否优于 CPU 实现？ | Outgoing-state update | 固定 Direct64 | 全部七种图像 workload 的绝对延迟；五类实现清楚命名 |
| Q2：是否有超出启用 AMX 的设计收益？ | 同一 outgoing update，固定 C64 | Direct64 | Mat64/Direct64 × AMX/AVX-512 BF16 的 2×2 消融 |
| Q3：收益在哪些输入和资源条件成立？ | Outgoing update | 固定 Direct64 | 全部 140 个图像/head/core 单元；同一 CPU-envelope 分母；另列绝对延迟扩展性 |
| Q4：收益能否传递到完整 core/layer？ | Core 与完整 trained layer 分别报告 | 固定 C32/SIMD policy | 对比集分别定义；主文给所有核数的结果表与 layer 时间分解；附录保留逐 case/process 图及 posthoc follow-up |
| Q5：数值与状态语义是否成立？ | 输出、state、continuation | 同一实现 | 独立 oracle、普通 SGLang wrapper、128K/256K operator history 的边界 |

每个小节按 Experiment → Result 展开。Setup 先给 workload 表、硬件、核绑定、计时边界、baseline 表和统计方法。历史 16-worker/TP 数据与当前 balanced-core campaign 分开，避免把不同 runtime 的结果混为同一对比。

CPU envelope 是 **13 个已测试 outgoing controls 的逐 process 最短延迟**：3 个 materialized AMX chunk、6 个 capped materialized/direct BF16 chunk、3 个 FP32 chunk，以及 SIMD。完整 core 的对比集为 C32 alternatives；完整 layer 则为 materialized AMX C16/C32/C64 与 SIMD。它们是不同边界的明确比较，不能互换。

图中 speedup >1 才是收益；绝对 latency 越小越好。1.30× 表示执行率提高 30%，等价于延迟降低约 23.1%。误差线仅为三次 process 的观测范围，不是置信区间。调优 control 是比较 envelope，不声称部署了 oracle scheduler。

## 科学结论保持不变

对 materialized AMX best，8/140 个图像/head/core 单元在三次 process 中均达到 1.30×；对完整 CPU envelope 为 2/140。收益集中于特定图像 request grouping、head 和核数。完整层实验包含小幅收益和回退，不达到 1.30×。因此当前证据支持限定的 AMX KDA operand-production 贡献，尚不支持完整模型 SLO/质量或全系统大幅加速的结论。

## 修改和复现入口

- [当前 PDF](../../paper/main.pdf)
- [主文的持久源文件](../../paper/main.source.tex)
- [Abstract 模板](../../paper/abstract.source.tex)
- [Evaluation 正文模板](../../paper/evaluation_results.source.tex)
- [对比项与阅读指南](../../reports/kda_system/EVALUATION_GUIDE.md)
- [逐 process 对比数据](../../reports/kda_system/system_evaluation_cells.csv)
- [绘图及数值生成器](system_evaluation.py)
- [复现流程](BALANCED_REPRODUCE.md)

上述三个 source.tex 文件是当前维护入口；main.tex 与 generated/ 内容是构建输出。report/finish 工作流保留本轮 prose 改动。one-time migration/polish 脚本只记录迁移历史，不应作为后续论文构建入口。
