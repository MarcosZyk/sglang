# llama.cpp KDA 与本项目 AMX prefill 的差异

固定上游 b13598 / a1798caa4710c4e0a59bdad63f2e8aae69e1b65f。
讨论对象为 Kimi-Linear-48B-A3B-Instruct 的 CPU KDA prefill；这是该场景下的设计局限，非正确性缺陷，也不能推广为整个 llama.cpp 不支持 AMX。

1. **计算形态**：GATED_DELTA_NET 的 CPU 实现逐 token 执行 FP32 SIMD recurrence，没有把 KDA 重组为适合 AMX 的 chunk 矩阵计算。llama.cpp 的 AMX 后端可服务部分 MUL_MAT，但未用于这个 KDA 算子。
2. **缓存组织**：上游已采用连续 key 维 state 布局和复用 cplan scratch，token 循环内没有反复分配。每个 token 仍分别遍历 state 做衰减、state×k、外积更新、state×q，并物化全长度中间结果；缺少我们的 chunk/小缓冲/窗口操作数组织。D128 FP32 单 head state 为 64 KiB，这些重复遍历首先是缓存流量，不能全部标为 DRAM I/O；W8 也不会把全部 state I/O 除以八。
3. **并行能力**：recurrence 任务数是 B×H，每个任务串行处理一整个 head 的 token 流。没有 head 内 value 并行；B1/H32 时 recurrence 最多32个有效 head任务，外围 norm/cast仍可以使用64核。

以上三项可由源码支持，但尚无分别归因的实测占比。总加速不能拆成三项独立贡献，也不能全部归因于 AMX。

接入公共 serving stack 后，三层比较表示“同一个 SGLang 模型栈内替换 KDA kernel”。公共投影、conv、gate/beta、gated norm、MoE、模型权重与输入一致；不是完整 llama.cpp 引擎与 SGLang 引擎的端到端比较。kernel 边界包括 Q/K normalization、必要的 BF16/FP32 转换、recurrence 与输出/state 写回，排除公共 conv、gate/beta 和 gated norm。实际 llama.cpp 模型的部分激活可以原本就是FP32；公共BF16接口引入的转换需明确披露。

## 公共浮点环境修正（2026-12-23）

[FTZ/DAZ 诊断](results/prefill_float_env_20261223/REPORT_CN.md)确认旧 test stack 的 G/V 已在数值 worker 内开启 FTZ/DAZ，L 则沿用未开启的环境。4K 真实请求的模型层 0、22、24 产生额外时延；首层原 recurrence 的 state 衰减阶段出现次正规值，代表 layer 1 基本不受影响。同输入原 kernel 开关对照首层为 382.856→50.009 ms（7.657×），而代表层仅 1.017×；开关前后的最终输出/state逐元素相等。一次模型请求配对中，20 次 KDA 解释了 515.576 ms 模型节省中的 508.183 ms，三层占 KDA 节省的 90.89%。

这项公共环境遗漏不是架构设计贡献。统一实际 64 个 worker 的 FTZ/DAZ 后，4K 的 L/V kernel、layer、model 直接收益约 10.230/2.063/1.775×；旧 model 的 2.234× 被放大。以上三项源码设计局限仍成立，但不能用旧 model 总收益给它们归因，也没有测出各项独立贡献。只验证了公平 4K 点，六长度旧表保留历史数值，其余长度待按同一公共策略重新采样。

本项目当前各 CPU 对照在计时前设置实际 OpenMP worker 的 MXCSR FTZ/DAZ（0x8040），计时后核验；环境控制与审计不进入 kernel/layer/model 时钟。原 GGML 浮点运算、dtype 与任务拆分均不改动。此结论针对移植比较栈的环境不一致，不是 llama.cpp 算法正确性错误；完整 llama.cpp 引擎的环境与性能不由本实验代替。

## 统一环境后的完整六长度复核

[新三层主表](results/prefill_llama_uniform_20261223/REPORT_CN.md)已完成固定64物理核、B1、1K–32K的完整同栈L/G/V比较。L/V kernel、layer、model直接收益范围为7.567–10.667/1.665–2.343/1.488–1.763×；G/V分别为2.422–2.800/1.120–1.246/1.102–1.121×。原/移植性能差最大4.52%，数值与实际worker环境检查通过，G/V数值二进制未改。

统一FTZ/DAZ后，L的20个KDA层最慢/最快中位时延比只有1.064–1.100，代表层与层均值接近，旧的少数层异常已消失。同一实际pair中，20个KDA C++body解释L/V model节省的92.22–99.95%；剩余区间单独记录，不全归因于recurrence。32K时L的KDA占model由16K的45.73%降到40.75%，G由17.96%降到14.83%，与model收益回落一致；剩余工作包括7个full-attention层及投影/MoE，没有分别测每项占比。不能要求代表layer与完整model的加速比相等。

一次模型加载，108个正式请求；全部FTZ/DAZ/RNE、零主计时扩容、绑核和清理恢复通过，原始样本及波动保留。此前六长度未统一环境的L成绩保留历史用途，论文使用新主表，公共浮点修复仍不算设计贡献。
