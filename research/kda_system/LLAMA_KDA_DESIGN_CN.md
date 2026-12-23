# llama.cpp KDA 与本项目 AMX prefill 的差异

固定上游 b13598 / a1798caa4710c4e0a59bdad63f2e8aae69e1b65f。
讨论对象为 Kimi-Linear-48B-A3B-Instruct 的 CPU KDA prefill；这是该场景下的设计局限，非正确性缺陷，也不能推广为整个 llama.cpp 不支持 AMX。

1. **计算形态**：GATED_DELTA_NET 的 CPU 实现逐 token 执行 FP32 SIMD recurrence，没有把 KDA 重组为适合 AMX 的 chunk 矩阵计算。llama.cpp 的 AMX 后端可服务部分 MUL_MAT，但未用于这个 KDA 算子。
2. **缓存组织**：上游已采用连续 key 维 state 布局和复用 cplan scratch，token 循环内没有反复分配。每个 token 仍分别遍历 state 做衰减、state×k、外积更新、state×q，并物化全长度中间结果；缺少我们的 chunk/小缓冲/窗口操作数组织。D128 FP32 单 head state 为 64 KiB，这些重复遍历首先是缓存流量，不能全部标为 DRAM I/O；W8 也不会把全部 state I/O 除以八。
3. **并行能力**：recurrence 任务数是 B×H，每个任务串行处理一整个 head 的 token 流。没有 head 内 value 并行；B1/H32 时 recurrence 最多32个有效 head任务，外围 norm/cast仍可以使用64核。

以上三项可由源码支持，但尚无分别归因的实测占比。总加速不能拆成三项独立贡献，也不能全部归因于 AMX。

接入公共 serving stack 后，三层比较表示“同一个 SGLang 模型栈内替换 KDA kernel”。公共投影、conv、gate/beta、gated norm、MoE、模型权重与输入一致；不是完整 llama.cpp 引擎与 SGLang 引擎的端到端比较。kernel 边界包括 Q/K normalization、必要的 BF16/FP32 转换、recurrence 与输出/state 写回，排除公共 conv、gate/beta 和 gated norm。实际 llama.cpp 模型的部分激活可以原本就是FP32；公共BF16接口引入的转换需明确披露。
