# 固定64物理核的 L/G/V 三层实验

问题：在公共模型栈中引入原始 llama.cpp CPU KDA 后，kernel 优势如何传递到完整 layer/model prefill；移植是否改变原kernel的输出、state或性能。

模型 Kimi-Linear-48B-A3B-Instruct，27层、20次KDA，B1/H32/D128，输入长度1K/2K/4K/8K/16K/32K。P64由后两个物理40核组各取32核，worker交错编号，计算核的全部SMT兄弟预留，辅助进程移到support核；使用现有隔离与恢复工具。所有构建、执行、验证、数据分析均在Docker。

L使用b13598原始GGML CPU graph，包括BF16适配、QK normalization、原GATED_DELTA_NET、输出/state写回；G与V保留已验证实现。只替换KDA，外围投影、conv、gate/beta、gated norm、MoE、权重和请求IDs公共。结果是公共SGLang模型栈的kernel替换实验，不是完整llama.cpp引擎的模型推理速度。

先在同一隔离会话内进行原适配器/新路径的六长度直接3组A/C/A，要求输出/state逐位一致。另用65 token随机非零state、不同storage、非零slot和续算验证绑定与数学。移植performance parity按直接配对latency差不超过10%验收，A/A如实记录，不自动删样本或重复。原适配器二进制来自ee20d3e63c，保持原目录；新适配器在build/native/llama_cpp/stack，新graph在build/native/llama_paper_graph，既有G/V二进制保留。

随后只加载一次模型。每长度G/V、L/V各3组A/C/A，每臂一次真实请求，同一请求采集三层时钟。复用预热后的workspace，主采样growth/pool miss为零。Prefill使用自然serving缓存，不引入decode的cold_all策略。单会话3600秒上限，不默认三加载/三block或门禁触发重跑。

kernel：layer1 recurrence core的C++ body，含QK norm/转换/输出及state写回，排除公共conv、gate/beta、gated norm与投影。
layer：完整decoder layer1。
model：同步完整model.forward，含20次KDA，排除客户端/调度/采样。
同一输入IDs的各端点输出token IDs需一致；kernel数值误差独立验收。

绝对V latency汇总同长度的六个正式V请求；G/V与L/V加速比各由自己的直接配对计算。另保存两种对照内的V中位数、所有A/A、范围与原始时钟，不能用绝对中位数相除或跨对照相乘代替直接收益。

复现原适配器时，从Git历史ee20d3e63c构建native/build_llama_cpp.py，然后恢复当前代码、构建--adapter-name kda_llama_stack及新的graph。依赖cmake==3.25.0安装至build/external/deps，原GGML源码由当前native/vendor/ggml内归档提供。远端项目非Git仓库，使用本地版本化源码传输；运行命令见config和最终provenance。
