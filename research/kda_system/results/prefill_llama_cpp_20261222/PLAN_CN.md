# llama.cpp 外部 CPU KDA prefill baseline

问题：固定 P64、B1/H32/D128、L=1K/2K/4K/8K/16K/32K，比较 canonical G、未修改的 llama.cpp/GGML CPU KDA 和 V。只做 kernel 层，不扩展到 layer/model 或 core scaling。构建预计几分钟，采样和功能检查预算1200秒；完成六负载、数值与实际绑核、零计时扩容、隔离恢复后停止。

使用现有 inputs/fixtures/prefill_full_l*.pt 的真实首个 KDA 层输入，公共 conv/gate/beta 激活和 G 的 chunk64 prefix 在计时外。各臂向同一持久 QKV/gate/beta/prefix buffer 刷新相同内容、恢复相同初始 state；这是冻结输入回放，不是之前 paper 主表的真实 serving 缓存/线程前序。重新采集本组 G/V，禁止将历史主表绝对时钟与本组 llama.cpp 相除。

上游固定 b13598/a1798caa4710c4e0a59bdad63f2e8aae69e1b65f。通过 native/llama_cpp.cpp 调用未修改的 GGML 图和 CPU 算子，包含 BF16->FP32 转换、模型原有 RMSNorm+scale QK normalization、GATED_DELTA_NET、BF16 output 和 final-state 写回。输入精度均为 BF16 QKV、FP32 gate/beta/state，输出均 BF16；GGML 算术保持其原有 FP32。G/V 用已有验证过的 .so，不重新构建、不修改数学代码。

计时为 C++ 完整 body，包括检查、共同 output zeroing、派发/同步和对应 kernel 全部阶段。GGML 图、buffer、cplan、threadpool 与 scratch 在计时前建立并预热；不调用会逐次分配 workspace 的 convenience API。GGML_OPENMP=ON，与 G/V 共用 iomp worker，防止额外 pthread pool 干扰。实际 worker 由 cpu_plan 的 interleaved P64 列表指定，预留全部 SMT 兄弟，使用已有 isolation helper。

每长度只有一个进程内3轮 G1/L1/V/L2/G2，构成共享同一次 V 的 G/V/G 和 L/V/L。两端均值除以 V 得到直接加速比；不删样本，不因 A/A 自动重跑。主表每长度选择 L->V 收益中位数对应的同一轮，G/L/V 三个时钟和比值严格来自该轮；全部配对的收益中位数另存。

功能先检查 T65/nonzero state 的独立 FP32 token recurrence，NRMS<=1e-4；每个完整负载检查 llama.cpp/G、V/G output 和 final state finite、NRMS<=0.02。所有正式输出应与各自的预热输出逐位一致；计时区间 reservation/growth 不增加。保留源码/二进制/上游 archive SHA、输入 SHA、全部样本与环境恢复记录。
