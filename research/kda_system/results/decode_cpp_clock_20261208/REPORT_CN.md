# Decode C++ kernel latency：B8 / 64 物理核

将统一主时钟移入 C++ 后，当前 CPU-native FuseRow1 相对 GPU-design CPU Base 的完整 kernel 收益为 **1.368×**，配对节省 **18.887 μs**。同一批请求的外层 operator 收益为 **1.185×**。本轮只改计时采集，生产计算与并行方式保持相同。

| 计时边界 | GPU-design CPU Base (μs) | CPU-native FuseRow1 (μs) | 配对收益 |
|---|---:|---:|---:|
| C++ 完整 kernel | 70.272 | 51.385 | 1.368× |
| 外层 operator，含 Python/torch.ops/C10 桥接 | 114.230 | 96.369 | 1.185× |

绝对值为各配对的 baseline 均值与 candidate 的中位数；收益为三组直接 A/C/A 的 `(A1+A2)/(2*C)` 中位数。C++ 三组收益为 1.343 / 1.379 / 1.368×，A/A median/max 为 0.221% / 1.732%，全部样本保留。

对同一请求的两个边界直接相减，Base/Fuse 的边界外开销中位数为 **44.164 / 44.984 μs**。这部分共同开销压低了外层加速比。该差值覆盖 Python route 和 torch.ops/C10 入口、返回等边界外工作，本轮没有再将它们拆分归因。移除的是 kernel 指标中的这部分计时，服务执行仍有这部分成本，不能据此称 layer/model latency 额外下降。

Base/Fuse 本来就各只有一次 C++ forward；这次在同一个函数的第一条业务检查前开始、全部阶段结束后停止。C++ 主时钟包含参数检查、conv/SiLU、gate/beta/QK norm、recurrence、gated norm、state 访问及 OpenMP 派发/同步；排除投影与 C++ 函数边界外的调用桥接。每次只有两个 steady_clock 时间戳，固定线程本地缓存32条；model开始计时前重置，停止计时后按Layer1的调用序号读取，核验每步20次KDA调用。没有新增每步 timing Tensor、动态时钟缓存或逐worker/逐phase探针。常规 decode benchmark 默认采这个主指标，保留外层指标；替代诊断库禁止混用。

实验使用 Kimi A3B、B8、输入128、输出64、H32/D128、64物理核、iomp ACTIVE、固定prefill S3，沿用全部SMT兄弟预留、每worker绑定一个逻辑CPU、服务核独立和原隔离/恢复机制。Docker内构建、数值检查、一次模型加载及分析；4预热请求、9主请求、567个实际DECODE batch步，首步EXTEND排除。模型加载加采样174.4秒，没有追加加载、block或自动重跑。源码提交 `3d2485547aa93db8b3f9f2b5e6ca1cc98b86635b`。

复用真实B8 fixture，从相同fresh conv/recurrent state核验clock off/on的Base/Fuse：输出及两份state逐位一致、finite、workspace增长为零，reset后无旧时钟记录。主请求输入/输出哈希一致，实际B8、20次C++记录/step、worker单核绑定及稳态workspace检查通过；隔离审计outside userspace overlap为0。实验后容器cpuset/paused设置恢复，服务进程清理、锁和30000端口释放，源码/二进制及原始归档SHA核验通过。

[配置](config.json)、[主表](kernel_cpp.csv)、[直接配对](kernel_pairs.csv)、[边界外成本](bridge_cost.json)、[数值检查](numerical_validation.json)、[最终恢复核验](final_sanity.json)、[来源](provenance.json)、[原始记录](raw_p64.tar.gz)及[归档清单](raw_manifest.json)已保存。原始归档包含所有请求、逐步时钟、服务日志和隔离/恢复记录。

本组支持当前B8/P64的完整C++ kernel比较。此前batch/core矩阵没有采这个主时钟，继续保留原计时标签；需要采用新边界的矩阵必须重新采集，本轮未扩测。
