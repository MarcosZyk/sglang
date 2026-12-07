# Q/K AVX-512 归一化修复：V2 集成与 A3B 8K 核查

## 版本和变更

统一 C++ KDA operator `kda_graph_ab_v2` 在 input projection 后、output projection 前仍一次调用，内含短卷积、gate/β、recurrent core、gated RMSNorm 四阶段。Python adapter 仅换用 V2 operator。

- GPU-flow baseline V7：原 V6 的平方和已由 ATen 编译成 AVX-512 ZMM 归约；V7 只把逐元素 FP32 缩放和 BF16 写回改为 AVX-512，不改变 C64 GPU-flow 阶段图。
- AMX arm：采用 `kda_cache_vecnorm`，在原 C32、mode 7、tune 447 实现上，用 16 路 AVX-512 归约 Q/K 平方和。其余 AMX 计算图不变。
- 原 V6 baseline 提交 `5938e4cc27` 和原 AMX 二进制仍可按旧报告复现；本报告所有 A/B 数字来自 V7 对新 AMX arm，不与 V1 结果拼接。

## 正确性与执行路径

V7 对 V6 的两次连续 4K A3B trace 和 5 组随机 finite 输入，输出与最终 state 均逐位一致。V2 完整 operator 的 7 用例覆盖 regular/safe gate、ragged、4096-token A3B、decode B1/A3B：baseline arm 对旧 V6 完整图输出及 state 逐位一致；AMX arm 对 V6 输出 NRMS 最大 0.004994，state NRMS 最大 0.000366。激活池在正式计时窗口无 miss，选定 layer 1 每次 model forward 恰好调用一次统一 operator；MoE 仍走 AMX CPU 路径。

真实 A3B 8192-token 请求因 serving 配置 `chunked_prefill_size=4096` 由同一请求的两次连续 4096-token EXTEND 构成；第二次的 prefix 长度为 4096，并继承卷积和 KDA state。另做 A3B 形状（H=32、D=128）的算子级 8K 整段 vs 2×4K 对照：V7 baseline 和 AMX arm 的输出、卷积 state、KDA state 均逐位一致，见[脚本](check_chunk_equivalence.py)与[记录](evidence/chunk_equivalence_8k.json)。该对照使用固定随机输入，未单独比较整个模型的 8K 单次 forward 与 chunked serving logits。6 组 baseline→AMX→baseline，逐 arm 同形状预热，每个正式请求都返回 token ID 288。另一次 8192-token 输入、32-token 输出的功能检查中，baseline→AMX→baseline 三次请求的 **32 个 output token 完全相同**，文本续写一致；请求耗时分别为 5050.1、4907.2、5063.7 ms。32-token 检查只有一组，不能据此报 decode 收益。

## 七指标：真实 serving，1-token 输出

下表的 prefill-kernel 与 prefill-KDA-layer 是选定 decoder layer 1 两次 4K 调用之和；e2e-prefill 是 TTFT。加速比为六组逐配对比值的几何平均；两列绝对时间为各 arm 中位数。此请求没有单独的 decode forward，因此 decode 三项没有采样。

| 指标 | V7 baseline | AMX 向量归约 | 配对加速比 | baseline A/A 最大偏差 |
|---|---:|---:|---:|---:|
| prefill-kernel | 28.14 ms | 12.23 ms | 2.338× | 22.98% |
| prefill-KDA-layer | 102.75 ms | 90.26 ms | 1.147× | 10.75% |
| e2e-prefill | 2866.87 ms | 2639.68 ms | 1.083× | 1.73% |
| decode-kernel | N/A | N/A | N/A | N/A |
| decode-KDA-layer | N/A | N/A | N/A | N/A |
| e2e-decode | N/A | N/A | N/A | N/A |
| e2e-total（1 token） | 2867.00 ms | 2639.80 ms | 1.083× | 1.73% |

**收益可信度：**既定 A/A 最大偏差门槛为 5%。本轮 e2e-prefill 和 e2e-total 通过；prefill-kernel 与 prefill-KDA-layer 未通过，只能视为方向性结果。这个门槛也阻止把 V2 与 V1 的 kernel 数字直接相除归因为归一化修复。

### A/A 尖峰核查（2026-11-30）

逐次 trace 表明最大偏差由少数单次尖峰造成，而非整个请求持续变慢。第 1 组末次 baseline 的选定层 MoE 两次 4K 合计为 54.37 ms，首个 baseline 为 45.15 ms，使 layer A/A 达到 10.75%。第 2 组末次 baseline 的 recurrent core 两次分别为 13.88、21.20 ms，首个 baseline 为 13.59、14.27 ms，使 kernel A/A 达到 22.98%；该组 MoE 基本稳定。其它五组 kernel A/A 为 0.6%–6.8%。请求级 TTFT A/A 最大仅 1.73%。每 arm 使用相同 8K input IDs，并在测量前单独预热一次。

Docker 事件确认 `amx-explore` 从 11:31:51 到 11:35:33 CST 暂停，覆盖测量窗口 11:33:24–11:35:26。`amx-a3b-bench` 无 CPU quota，cgroup `nr_throttled=0`。主机 `sar` 在包含启动和测量的 11:30–11:40 十分钟区间显示 240 CPU 整体空闲 87.90%、可用内存约 443 GB；因此没有持续的整机 CPU 或内存饱和证据。不过服务器还运行 QEMU VM 与平台进程，VM 的亲和性覆盖实验使用的 CPU；固定实验线程亲和性并不保证核心独占。历史 `sar` 只有十分钟粒度，且该区间包含模型加载，无法证明哪一个进程造成了单次尖峰。线程调度延迟、内部并行 barrier、缓存/内存干扰或频率变化仍需逐请求的 CPU 时间、上下文切换与核心频率记录才能区分。

选定层的其他两次 4K 合计中位数：短卷积 V7/AMX 5.30/5.23 ms，gate/β 1.92/1.81 ms，gated RMSNorm 2.95/3.86 ms，输入投影 14.22/14.52 ms，输出投影 5.13/6.57 ms，MoE/FFN 42.87/44.58 ms。各项独立取中位数，不能简单相加求层总时间；而且短卷积、gated RMSNorm、输出投影和 MoE 的 A/A 也存在波动。AMX arm 的输出归一化和输出投影回退仍需固定输入与页放置后归因。

## 归一化本身的隔离证据

此前独立 A3B 2×4K core 实验中，AMX Q/K 归一化加 gate exp 的带插桩阶段为原版 2.871 ms、向量归约版 1.510 ms；无插桩 core 三个进程的中位配对耗时比方向一致，约 1.127×，但 A/A 最大偏差未过门槛。baseline V7 的 Q/K 阶段分别约缩短 0.14–0.22 ms，整个 baseline core 的变化小于 A/A 波动。因而 V7 是消除标量 BF16 输出循环的基础适配，不是新 GPU/CPU graph 设计点。

原始记录：[完整 operator 7 用例](evidence/validation.json)、[真实 8K serving](evidence/a3b_8k_graph_ab_steady_20261130T033151Z)、[32-token 功能检查](evidence/a3b_8k_32tok_smoke_20261130T033614Z)。复现方式见 [README](README.md)。
