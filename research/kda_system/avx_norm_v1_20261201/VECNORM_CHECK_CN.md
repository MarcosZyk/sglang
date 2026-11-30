# KDA Q/K 归一化 AVX-512 向量归约检查

## 结论

当前冻结的 AMX core 在 `norm_row` 中用 AVX-512 做 Q/K 缩放和 16 路 gate exp，但 BF16→FP32 后的 Q/K 平方和仍受连续标量 `vaddss` 归约链限制。隔离候选版将 128 维拆成 8 个 16 路 AVX-512 向量，用 ZMM 上的 FMA 累加和短水平归约。编译产物确认执行 `vpmovzxwd zmm`、`vfmadd*ps zmm`，原先逐元素的标量加法链已消失。gate exp、缩放、chunk 图和 state 更新保持不变。

带插桩的关键 worker 上，Q/K 归一化 + gate exp 阶段从 **2.871 ms** 降为 **1.510 ms**（两次 4K，21 个 profile 窗口中位数，下降约 47%）。这是阶段内部归因，不是正式 core 加速比。新阶段仍包含不变的 gate exp、BF16 转换和缩放；这些部分没有单独计时，不能声称归一化已达到硬件峰值。A3B H=32 的图只有 32 个活跃 head worker，仍未填满 64-core 配置。

## 对照边界

以冻结的 `kda_cache.cpp` 为唯一输入，只替换 `norm_row`，并改名 namespace 与该函数符号，生成两个隔离二进制：无插桩 `kda_cache_vecnorm` 和带 `KC_PROFILE` 的 `kda_cache_vecnorm_profile`。原始二进制和 GPU-flow V6 baseline 均不变。编译参数为 `-O3 -march=native -DCPU_CAPABILITY_AVX512 -fopenmp`。实测确认 vector profile 与 vector 普通版、normal profile 与 normal 普通版输出和最终 state 各自逐位一致。源码、二进制、trace SHA-256 均写入原始 JSON。

负载是训练后 A3B layer 0 的真实 4096-token 数值 trace，连续调用两次，state 连续推进；B=1、H=32、D=128、C=32、mode 7、tune 447。三次独立 Docker 进程，每进程 11 个随机顺序计时窗口；每个窗口包含两份 normal A/A 和两份 vector A/A，每份 3 次计时取中位数。输出缓冲预留，所有计时窗口 activation pool miss 为 0。它是独立 core 测试，不是完整 serving layer 1 或 e2e。

## 数值检查

| 对冻结 AMX 版 | 输出 NRMS | 最大绝对误差 |
|---|---:|---:|
| 第一次 4K | 0.000531 | 0.001953 |
| 第二次 4K | 0.000618 | 0.001953 |
| 最终 FP32 state | 0.000307 | 0.000551 |

FP32 求和顺序改变，因此不要求与原版逐位一致。输出和 state 都有限值；上述 NRMS 均低于此探索脚本的 0.001 检查线。此处尚未验证完整模型的长文本输出。

## 性能观察与 A/A 门槛

| 独立进程 | 冻结 AMX core 中位数 | 向量归约 core 中位数 | 窗口配对耗时比 | 原版 A/A 最大偏差 | 候选 A/A 最大偏差 |
|---:|---:|---:|---:|---:|---:|
| 0 | 10.923 ms | 9.778 ms | 1.126× | 5.18% | 28.51% |
| 1 | 11.324 ms | 9.722 ms | 1.138× | 17.94% | 28.99% |
| 2 | 10.912 ms | 9.779 ms | 1.118× | 5.19% | 15.34% |

三个进程的窗口配对比值方向一致，几何平均约 1.127×，相当于 core latency 约降 11%。但是原版与候选版的 A/A **最大偏差均未通过既定的 5% 门槛**；不能把 1.127× 当成已冻结的正式收益。带插桩的 Q/K + gate 阶段 2.871→1.510 ms，以及带插桩 core envelope 11.051→9.775 ms，从归因上支持改进来自该阶段。计时包含频率和主机共享负载的波动，不能进一步声称峰值利用率。

**状态更新：**这份报告记录隔离验证时的候选状态。该向量归约现已接入 [V2 统一 operator](../gpu_graph_ab_v2_20261201/README.md) 的 AMX arm，并完成真实 A3B 8K serving 与 32-token 连续生成检查。V2 的 kernel/layer A/A 波动仍超过 5% 门槛，其收益只作方向性观察；完整结果见 [集成报告](../gpu_graph_ab_v2_20261201/INTEGRATION_8K_CN.md)。

复现：[构建脚本](build_vecnorm.py)、[采样脚本](bench_vecnorm_2x4k.py)、[汇总脚本](analyze_vecnorm.py)、[三次原始采样](evidence/vecnorm_2x4k_20261201_v1)。
