# 预分配 gated RMSNorm 后的最新 prefill layer latency breakdown

## 采样口径

- **A3B**：SGLang 实际服务的第 1 个 KDA decoder layer，B1、1286-token prefill；v3 统一 C++ operator，64 个物理核心，2 次预热、6 次正式采样。交付的 6 条正式 trace 全是 `EXTEND`，没有 decode 采样。一个 layer 包括 KDA attention、边界计算及 MoE。
- **大 Kimi**：moonshotai/Kimi-K3 训练权重、图像派生的 1024-token 输入、dense layer0；在 Docker 内通过真实投影、v3 统一 operator、输出投影、残差和 MLP 构建单层。2 次预热、5 次正式采样。它是单层 harness，不是 K3 serving。
- 表中 ms 均为逐轮中位数；各阶段独立取中位数，**不能直接相加**。百分比使用同一轮内的配对比例中位数。宿主 CPU 未独占，本轮是插桩诊断，不是正式七指标收益实验。

## A3B：真实服务 layer1

| 边界或阶段 | 中位数 ms | 占整层 | 说明 |
|---|---:|---:|---|
| 整层 | **59.41** | 100% | 6 轮范围 57.94–82.52 |
| KDA attention | 34.18 | 约 57.5% | 包含输入投影、统一 operator、输出投影等 |
| 输入投影 | 4.47 | 7.5% | 第 0 轮 22.89 ms，是整层离群值的主要来源 |
| **统一 KDA operator** | **26.14** | **41.7%** | C++ 调用的 Python wall clock |
| ↳ 短卷积 | 10.06 | 15.7% | 当前 operator 内最大的已归因 KDA 阶段 |
| ↳ gate / β | 7.68 | 12.5% | 衰减门和 β 的生成 |
| ↳ KDA recurrence | 2.72 | 4.5% | AMX KDA core |
| ↳ gated RMSNorm | **0.99** | **1.5%** | 预分配后；6 轮范围 0.70–1.11 |
| ↳ operator 其余 | 4.48 | 约 7.5% | operator wall 减去 5 段 C++ 时钟；尚未归到具体拷贝/释放/调度 |
| 输出投影 | 1.37 | 2.3% | attention 内 |
| **MoE / FFN** | **24.86** | **41.9%** | 与 attention 并列主要耗时 |
| ↳ routed experts | 22.94 | 约 92.3% MoE | MoE 主体 |
| ↳ shared experts | 1.42 | 约 5.7% MoE | 其余 router/topk/包装很小 |

operator 内四个 KDA 计算阶段（短卷积、gate/β、recurrence、gated RMSNorm）的**逐轮合计再取中位数**为 **21.58 ms**，配对占整层 **34.0%**。norm 已从 [v2 同形状层采样](../../gated_norm_diagnosis_20261128/a3b_prefill_layer/layer_trace.jsonl)的 19.01 ms 降至约 1 ms；下一步若继续缩短 KDA graph，短卷积、gate/β 及约 4.5 ms 的 operator 未归因时间更值得细查。

attention 包装层另有未归因时间：6 轮里有 4 轮约 3.8–4.2 ms、2 轮约 0.07 ms。它已含在 KDA attention 中，尚不能断言是中间张量拷贝。工作区容量检查在 layer 计时开始前执行，正式请求中位数约 0.021 ms；第一次 1286-token warmup 扩容和预触页约 7.87 ms，属于该请求模型 forward 的一次性成本。

## Kimi-K3：真实权重 dense layer0

| 边界或阶段 | 中位数 ms | 配对占整层 | 说明 |
|---|---:|---:|---|
| 整层 | **672.51** | 100% | 5 轮范围 573.20–846.92 |
| 输入归一化 | 10.34 | 1.6% | 在统一 operator 之前 |
| Q/K/V 输入投影 | 115.60 | 17.2% | harness 中三个分开的 `F.linear` |
| gate/β/norm-gate 输入投影 | 36.35 | 5.6% | 仍在统一 operator 之前 |
| **统一 KDA operator** | **77.99** | **11.4%** | 5 轮范围 74.26–82.27 |
| ↳ 短卷积 | 26.28 | 3.8% | v3 operator 内 |
| ↳ gate / β | 31.10 | 4.4% | v3 operator 内 |
| ↳ KDA recurrence | 4.47 | 0.7% | v3 operator 内 |
| ↳ gated RMSNorm | **4.81** | **0.7%** | 预分配后 |
| ↳ operator 其余 | 8.65 | 1.3% | Python wall 与 C++ 分段时钟之差，未归因 |
| 输出投影 | 14.88 | 2.3% | operator 后 |
| **残差与 MLP** | **407.89** | **61.5%** | harness 的 PyTorch 实现 |
| ↳ residual mixing / post-attention norm | 30.45 / 15.19 | 4.5% / 2.1% | |
| ↳ MLP gate/up 投影 | 118.20 | 17.4% | |
| ↳ MLP activation | 216.91 | 33.2% | 当前 harness 的多次 ATen 运算 |
| ↳ MLP down 投影 | 24.63 | 3.7% | |

K3 的四个 KDA 计算阶段逐轮合计中位数 **67.47 ms**，配对占整层 **9.6%**。K3 全层总时间的波动主要出现在输入投影（合计 87.77–326.82 ms）；统一 operator 自身较稳定。因此这份单层 harness 可用于定位阶段，不应直接当作大 Kimi 服务收益。其 MLP activation 也只是当前 harness 的实现耗时，不能代表已优化 serving kernel。

## 验证与后续判断

A3B 六轮输出 token 哈希一致，v2/v3 服务输出哈希相同。K3 v3 对 v2 的 operator 输出、卷积状态和 KDA 状态逐元素一致；完整层对独立 oracle 的 normalized RMS error 为 0.00379。统一 C++ 源 SHA256 为 `735ab8eb435ca9aa971e66eb1bbe2e9105753cd54931d7b0bf1d1d5d4bac6f5d`，二进制 SHA256 为 `9e1f1803792e72399595252dec1c186f9e3d3945793b4231719bb970e797b3e5`；Docker 镜像 digest 为 `sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`。

当前判断：预分配已消除 prefill norm 的主要开销。A3B 的本层延迟主要由 MoE、短卷积和 gate/β 构成；K3 单层的主要开销在 MLP 与投影。operator 内的 4–9 ms 残差值得下一轮单独插桩，当前证据还不能把它归因到数据拷贝。

原始数据：[A3B trace](../a3b_prefill_layer/layer_trace.jsonl)、[A3B 运行状态](../a3b_prefill_layer/status.json)、[K3 分项窗口](./k3_layer.json) 与 [K3 采样脚本](../k3_layer_breakdown_v3.py)。
