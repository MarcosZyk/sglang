# KDA 收益汇报的七指标口径

后续 KDA kernel、layer、serving 对比均按以下固定顺序汇报。每个指标给出 baseline 毫秒、候选毫秒、配对加速比、重复进程范围和样本数。指标不可测时写 N/A 并说明边界，不从另一模型或另一实验拼接。

|顺序|指标|本项目的主计时边界|
|---:|---|---|
|1|prefill-kernel|实际 prefill forward 中，选定 KDA decoder layer 的 recurrence core 耗时。排除 gate/beta 准备、投影、卷积和输出处理。|
|2|prefill-KDA-layer|同一 decoder layer 的完整 inclusive prefill forward，含 KDA attention、残差、norm 和 MLP/MoE。|
|3|e2e-prefill|从请求提交到首 token 返回，取 cohort 内 E2E 中位请求对应的 TTFT。|
|4|decode-kernel|实际 decode forward 中，同一 decoder layer 的 KDA recurrence core 耗时。|
|5|decode-KDA-layer|同一 decoder layer 的完整 inclusive decode forward。|
|6|e2e-decode|同一 E2E 中位请求从首 token 到完成的耗时，等于该请求 E2E 减 TTFT。|
|7|e2e-total|组内请求 E2E 中位数。单个原始 cohort 中严格等于 e2e-prefill + e2e-decode。|

## 模型与 phase

- A3B serving 的选定层为 decoder layer1，即第一层 KDA/MoE 层。K3 单层实验的选定层为 dense decoder layer0。表头必须写模型、层号、负载、输入/输出 token、batch、baseline 与候选实现。
- prefill/decode 以实际 forward mode 划分，不以提交的请求数推断实际 batch。一个 cohort 内的 kernel 与 layer 时钟，分别累计对应 phase 的所有实际 forward。
- 上述 kernel 指需要解释其加速比的 KDA recurrence core。完整 KDA backend graph 可作为 kernel 与 layer 之间的补充指标，边界取选定层的 `RadixLinearAttention.forward`：短卷积、KDA 输入准备、recurrence core 和 backend 状态/输出衔接；输入投影、输出 gated norm/投影及 MoE 均在该边界之外。全模型所有 KDA core 累计也可保留，但两种补充指标不能替代七项主指标，不能与单层 inclusive 时钟混为一个分母。
- 没有完整模型运行的 K3 实验，其 e2e-prefill、e2e-decode、e2e-total 写 N/A；不能引用 A3B E2E 填充。

## E2E 请求选择

对每个原始 cohort，按请求 E2E 时延排序。奇数 batch 取中间一条，偶数 batch 取中间两条的算术均值；这同样用于三项 E2E 指标，因此该 cohort 内三项时钟可加。候选与 baseline 的中位排名可能落在不同请求 ID 上：它是组内典型请求的指标，不能冒充同一请求的因果效应。保留逐请求原始时钟及请求 ID。独立计算的 TTFT 中位数和 TPOT 可以另列为辅助 serving 指标，但不替换 e2e-prefill/e2e-decode。

B>1 时，kernel/layer 是整个 cohort 的累计执行时钟，三项 E2E 是中位请求时延。这七项的加速比可以并列复核，但局部毫秒数不可直接除以中位请求 E2E 做 Amdahl 归因。若要归因，另外报告同一 cohort 的最后完成墙钟、所有 KDA core 累计和对应的 core-only 反事实。端到端 phase 包含调度、采样和传输，不能称作纯模型 prefill/decode 计算。

## 汇总与验证

1. 在同一模型加载、同一 case、同一实际执行几何内，取两个同实现 baseline（A/B）耗时均值除以候选耗时，得到每个进程的配对加速比。
2. 同一 case 的进程配对比值取几何平均；跨 case 的完整矩阵再取几何平均。绝对 baseline/候选毫秒数分别取跨进程中位数；这些独立展示的中位数不要求相加或相除得到几何平均。
3. 主表先列七项总体收益，再为每个既定 workload 按相同顺序列七项：baseline ms、候选 ms、配对比值、进程范围。未完成的矩阵不报告完整矩阵 GM。
4. 同时保留实际 batch/core 调用核对、输出 token 数和输出 ID 对比、A/A 波动、完整源码与镜像/模型版本。模块级插桩诊断与无阶段插桩的 serving 主收益分开报告。不得将输出路径变化或其它算子波动直接归因给 KDA core。

基线示例及其可复算数据：`reports/kda_system/serving_layer_ablation_20261126/seven_metric_review_20261126/`。该示例复用原六种负载和三次独立模型加载，没有增加负载类型。
