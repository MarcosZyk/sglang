# A3B 8K serving：value-only 与共享 preparation 的增量复核

## 结论

在这次固定实现、独立模型加载的 A3B serving 实验里，选定 KDA layer 1 的 **prefill recurrent kernel**：

- 单核 head owner **O**：12.627 ms；
- 双核 value-only **A**：10.776 ms；
- 双核共享 preparation **T**：10.769 ms。

三个进程配对的几何平均为 **O→A 1.204×、A→T 0.999×、O→T 1.203×**。A→T 的三组比值为 **1.001、0.996、1.001×**，因此当前 serving 数据没有显示共享 preparation 的增量收益。value-only 已经拿到这轮 O→T 的几乎全部 prefill-kernel 收益。三组 A/T 均生成相同的 32 个 token IDs。

本轮 prefill-kernel 最大进程内 A/A 为 **15.1%**，超过项目预设的 5% 正式门槛。因此这些数值是方法学复核，不是论文正式加速比。A/T 进程中位数非常接近，但不能将“共享 preparation 永远没有收益”作为普遍结论。

## 实现差异

- **O**：32 个 head owner 各持有一个 head 的 state，按 C32 chunk 顺序推进；一个 head 使用一个核。
- **A（value-only）**：每个 head 分给两个核，各持有 64 个 value 行和对应 state；两个核**分别重复计算**同一 chunk 的 Q/K/gate/块内系数等 preparation。配置为 `pv=2, prep_mode=1, W1`，没有跨核共享 preparation 的窗口 barrier。
- **T（shared preparation）**：同样两个 value/state shard；两个核按 chunk 分摊 preparation，每个 chunk 仅准备一次，通过共享缓冲供两核消费。配置为 `pv=2, prep_mode=0, team W8`，每个窗口有局部 barrier。

A→T 同时改变了 preparation 的重复/共享方式与窗口同步策略，是**整个共享准备方案**相对 value-only 的增量，不应拆解成单一硬件机制的收益。短卷积、gate/β、gated RMSNorm、投影、MoE 和 decode graph 不变。

## 测量方法

模型为 Kimi-Linear-48B-A3B-Instruct，revision `e1df551a447157d4658b573f9a695d57658590e9`；真实 SGLang CPU serving，batch 1，64 个绑定物理核，8K 输入、32-token 输出。当前配置把 8K prefill 执行成两次 4K EXTEND，随后 31 次 DECODE。关闭 radix cache。三条路径共用同一个完整 C++ graph 二进制，SHA256 `7de20aad8ec60c09a293b0a22a7e531a93080658bd1d6f4fbc8e9c6f6100b4b8`，在 `amx-a3b-bench` Docker 内运行。

每条路径有 3 次独立模型加载；每个服务进程从启动到结束只用一种实现，3 次预热、6 次正式请求。A/T 进程按 A0/T0/T1/A1/A2/T2 交错运行；O0/O1/O2 随后补测，使用同一 graph 二进制，但没有与 A/T 时间交错，因此 O→A/O→T 更易受主机时段漂移影响。每个进程先取 6 次请求中位数，再按种子计算 O/A、A/T、O/T 比值，最后取几何平均。下表毫秒为三个进程中位数的中位数，不能用表中毫秒直接相除替代配对比值。A/A 是进程内相邻两次同实现请求的绝对差除以均值，在九个进程中取最大值。

## 七指标

| 指标 | O (ms) | A (ms) | T (ms) | O→A | A→T | O→T | 最大 A/A |
|---|---:|---:|---:|---:|---:|---:|---:|
| prefill-kernel | 12.627 | 10.776 | 10.769 | 1.204× | **0.999×** | 1.203× | 15.1% |
| prefill-KDA-layer | 95.168 | 89.235 | 90.352 | 1.057× | 0.970× | 1.026× | 13.8% |
| e2e-prefill | 2834.188 | 2618.055 | 2624.933 | 1.099× | 0.971× | 1.067× | 13.7% |
| decode-kernel | 1.540 | 1.462 | 1.534 | 1.023× | 0.974× | 0.997× | 24.0% |
| decode-KDA-layer | 56.466 | 56.692 | 57.132 | 1.007× | 0.985× | 0.992× | 15.0% |
| e2e-decode | 2467.015 | 2432.460 | 2426.855 | 1.014× | 0.990× | 1.005× | 26.7% |
| e2e-total | 5342.483 | 5058.711 | 5129.914 | 1.057× | 0.977× | 1.033× | 19.8% |

Layer、e2e 和 decode 的 A/A 均未通过 5% 门槛，尤其 O 的部分请求和 T 的第三个进程有非 core 尖峰；表中的这些比值只说明观测值，**不能据此宣称 T 让 layer/e2e 变慢**。decode 的算法路径在三条 prefill 路径中相同，不应归因于 preparation 策略。九个完成的服务进程中，所有正式请求的生成 token IDs 完全相同。

## 与旧的独立 core 结果

此前训练后 A3B layer0 trace 的连续调用 microbenchmark 给出：4K 单核 O 4.805 ms、复制准备的 A 3.822 ms、共享准备 W8 的 T 3.261 ms；配对 O→A **1.246×**、O→T **1.474×**，直接 A→T 约 **1.17×**。该实验的 A/A 也超过 5% 门槛，仅用于探索。它没有完整 model forward 的层间执行状态，所以其约 1.17× 的 A→T 增量不能移植到真实 serving。新的固定实现对照表明，在本次 serving 条件下 A/T kernel 几乎持平。

目前只能确认：T 减少了重复 preparation 的 CPU 工作，但在真实 serving 中**没有测到对应的 wall time 增益**。窗口 barrier、缓存状态、频率及跨层调度可能共同改变临界路径；现有数据不足以单独归因某个硬件事件。论文的第二项收益应先表述为 **head 内 value 维度并行**；把“并行并共享 preparation”单列为有收益的设计点，需要更稳定的 serving 证据。 后续的 [自旋同步专项复核](../sync_diagnosis_20261201/SYNC_DIAGNOSIS_CN.md) 测到 T 的 critical worker 存在明显等待，但空 barrier 的原子交接仅约 2.5 µs/17 次；W16 未带来稳定 serving 收益。

## 证据与运行状态

- [三路径聚合](summary_three.json)；[原始状态、逐层 trace 和 server log](evidence/)；[聚合脚本](aggregate_three.py)。
- [隔离 graph 构建](build_graph_prep.py)、[A/T 固定实现入口](run_prep_serving.py)、[O 固定实现入口](run_owner_serving.py) 和各自 Docker host 脚本可复现配置。
- 一次 T1 服务启动前因容器 `/dev/shm` 被旧 DeepSpeed IPC 缓冲占满而失败，**未进入测量，也未纳入聚合**。运行项目现有的 `cleanup_stale_shm.py` 安全回收无进程引用的缓冲后重跑完成；收据为 `shm_cleanup_20261201T075625Z.json`，结束后又清理本轮残留，收据为 `shm_cleanup_20261201T081825Z.json`。实验结束已恢复 `amx-explore`。
- 服务器原始记录位于 `/home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research/reports/kda_system/head_graph_ablation_20261201/value_only_serving_20261201/`。
