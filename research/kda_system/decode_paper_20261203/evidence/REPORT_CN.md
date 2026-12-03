# Decode 论文实验：完整融合算子与 decoder layer

固定64个物理核预算和同一CPU集合，Kimi-Linear-48B-A3B-Instruct、BF16、TP1；batch扫描1/2/4/8/16。所有程序、测量、验证、统计和绘图在AMX Docker中运行。

只比较修复后的GPU三阶段CPU迁移基线Base与最终whole-head方案FuseRow1。本轮没有优化步骤消融或model/E2E收益表。旧实验及其消融数据保持独立归档。

## 计时边界

kernel在本报告专指完整KDA decode融合算子：short-conv/SiLU、gate/beta/QK归一化、recurrence/state更新/readout、gated RMSNorm，含同步调用端dispatch，排除输入/输出投影。Base的三个阶段与FuseRow1的单入口取相同完整边界。它与METRIC_CONTRACT中的recurrence-only decode-kernel不同，后者仍为N/A，不能直接混用分母。

layer是实际SGLang decoder layer1的inclusive同步forward，包含attention/projections、残差/norm和MoE。kernel/layer从同一请求的63次纯DECODE forward取数；主表除以63得到每步batch时延，不除以batch，也不是单token摊销时延。

## 负载与配对

每请求使用固定128 input IDs，生成64 tokens；首token来自prefill，其余63步实际batch=B、tokens=B，没有mixed decode。所有arm共享此前S3 prefill、模型权重、MoE/投影实现与容量设置。禁用请求缓存，cached_tokens=0。

三次独立模型加载；每次先对所有batch/arm预热两轮（各8输出tokens），再随机化batch与重复次序，各batch运行3组Base/FuseRow1/Base。共135主cohort、837请求、45配对组、8505次选定层decode forward。8输出tokens的pilot与所有warmup不进入主统计。

每加载内取三组配对比值的中位数，再跨三个加载取几何平均。绝对毫秒独立取进程内中位数及跨加载中位数，因此展示的毫秒相除不要求等于配对比值。误差条是三加载min/max，不是置信区间；保留全部慢样本。

64核是相同预算：B1有32个whole-head owner，B≥2有足够head任务使用64 workers。CPU亲和性没有隔离同机其他工作负载；等待策略见publication_check.json中的实际worker记录。

## 主结果

|Batch|Base kernel µs/步|Fuse kernel µs/步|Kernel ×|Base layer ms/步|Fuse layer ms/步|Layer ×|最大A/A kernel / layer|
|---:|---:|---:|---:|---:|---:|---:|---|
|1|105.034|73.841|1.4219|1.478936|1.415796|1.0422|23.0% / 10.1%|
|2|114.243|79.453|1.4336|1.641432|1.599523|1.0337|14.3% / 14.0%|
|4|130.781|92.889|1.3879|2.006968|1.983095|1.0196|16.5% / 8.9%|
|8|171.804|122.381|1.3715|1.945499|1.932699|1.0062|22.2% / 9.5%|
|16|217.637|174.105|1.2644|2.244846|2.270126|0.9962|15.2% / 10.9%|

五batch等权观测几何平均：kernel **1.3745×**，layer **1.0194×**。该汇总不对应线上batch分布。

10个batch×指标单元中 **10个未通过最大A/A≤5%门槛**；未通过单元仅作诊断，不能作为正式验收收益，也不能以微小layer变化证明稳定有效。

|Batch|基线kernel占layer|候选kernel占layer|Kernel三加载范围|Layer三加载范围|
|---:|---:|---:|---|---|
|1|7.1%|5.3%|1.4030–1.4488|1.0326–1.0587|
|2|7.0%|5.0%|1.4047–1.4522|1.0257–1.0456|
|4|6.4%|4.7%|1.3502–1.4392|1.0098–1.0375|
|8|8.5%|6.4%|1.3448–1.3922|1.0038–1.0101|
|16|9.7%|7.7%|1.2414–1.3027|0.9729–1.0264|

占比使用同一配对组中完整decode算子与同次layer时钟直接相除，随后分别汇总。layer其余工作包括投影、MoE等；不能将这些模块的波动全部归因于decode优化。

## 正确性与来源

本轮Base/FuseRow1连续64步的60组数值比较通过（3种子×5batch×normal/safe gate×FP32/BF16 conv history），输出NRMS<2e-3、state NRMS<2e-6，conv history逐位一致。原实现冻结的687条分支/独立FP64验证作为此前证据另存，不重复计入本轮比较。旧Legacy严格连续对照的2项舍入失败不属于本轮Base分母，也没有改写成全通过。

主请求全部64输出token IDs一致；源文件/native SHA、同输入SHA、实际decode几何、64个唯一物理核及steady decode workspace零增长核查通过。各加载完成后仅清理该加载新建且已无人打开/映射的DeepSpeed IPC段，审计在各serving目录的ipc_cleanup.json中。

[数据CSV](decode_main.csv) · [原始配对](paired.json) · [核查记录](publication_check.json) · [64步数值](validation_64step.json) · [收益图](figures/decode_speedup.pdf)。源代码入口和复现说明见../README_CN.md。
