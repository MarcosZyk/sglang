# A3B head-team 自旋同步复核（2026-12-01）

## 问题与结论

方案文档的约 **1.4×** 是独立 recurrent core 中 **单 head owner O→双核共享准备 T** 的目标/探索结果；其直接 **value-only A→T** 增量在旧连续调用里约为 **1.17×**。固定实现的真实 8K serving 中，O→A 约 1.20×、A→T 约 1.00×，因此需要检查 T 的局部自旋同步。

**结论：没有发现自旋 barrier 的原子交接本身异常慢或数值实现错误。** 在与 SGLang 相同的 64 核绑定及 32 个 team 配对下，空工作量的同款 barrier 做 17 次交接中位只需 **2.35–3.13 µs**，每次约 **0.14–0.18 µs**。带真实 KDA 计算时，同步点的等待可以达到 **0.7–1.1 ms/4K 的 critical-worker 累计时间**；它主要反映搭档准备/消费完成得较晚，而非原子操作本身耗时。这个等待暴露了 T 的静态 50/50 分工与共享数据依赖，是性能设计限制，不能把它直接等同于可删除的纯同步开销。

把窗口由 W8 增到 W16、每个 head 的窗口 barrier 从 16 次减到 8 次（另有一次 head 结束同步），没有在真实 serving 带来稳定改善。W16 与 W8 在 layer1 真实输入上输出和最终 state 逐位一致。现有结果不支持“只要减少自旋次数就能恢复旧的约 1.4×”的判断。

## 实现检查

[team core](../../cooperative_head_20261130/cooperative_head.inc) 整次 prefill 只进入一个 OpenMP 并行区。A 的两核各自重复准备全部 chunk，value/state 各处理 64 行，窗口内没有跨核 barrier。T 的两个核在 W8 内各准备 4 个 chunk，经过一次 `alignas(64)` 的 team-local spin barrier 后，分别消费共享准备数据并推进私有 state；head 结束再同步一次以安全复用缓冲。4K/C32 共 128 个 chunk，即 16 个窗口加一次 head 结束同步。此路径没有每窗口反复 fork/join，也没有全局 barrier。实测 32 个 team 中 31 个同物理域，一个跨域；跨域不是所有等待的共同条件。

此前团队正确性验证已覆盖 W8 输出/state 逐位一致及故意延迟一方的双缓冲时序压力测试。本轮又验证 W16 对真实 A3B layer1 4096-token 输入的输出/state 均与 W8 **逐位一致**，收据见 [W16 validation](w16_validation.json)。没有发现这次 A/T 差异由错误派发或 buffer 复用数据竞争造成的证据。

## 真实 serving 选定层的 worker 诊断

另编译诊断 graph，使原 `kda_cache_team` 计算代码走其现有 `profile_prefill` 入口；每个服务进程固定 A 或 T。A/T 各 2 次独立模型加载，每次 1 次预热、2 次 8K 正式请求；每个请求在选定 layer1 有两次 4K EXTEND，因此各有 **8 次选定层 4K worker profile**。两路的 32 个输出 token IDs 一致。下表为 8 次调用的中位，`sum` 是 64 worker 时钟之和，不能当作 wall time。

| 选定 layer1，单次 4K | A：复制准备 | T：共享准备 W8 |
|---|---:|---:|
| critical worker loop | 5.382 ms | 4.855 ms |
| critical worker preparation | 2.874 ms | 1.792 ms |
| critical worker value 消费 | 2.477 ms | 2.429 ms |
| critical worker barrier wait | 0 | **0.735 ms** |
| 64 worker preparation sum | 158.6 ms | 110.4 ms |
| 64 worker value 消费 sum | 138.3 ms | 149.0 ms |
| 64 worker barrier wait sum | 0 | 18.9 ms |

T 的 critical worker barrier wait 范围为 **0.007–1.408 ms**，中位占其 loop 约 **15%**。旧独立 core 报告的“等待只占 worker 总时间约 3%”是对所有 worker 求和后的占比，不能代替 critical-path 等待。T 的 8 次最慢 worker 都是 team rank 0；在这些 team 中，其搭档的 preparation / consume 中位分别为 **2.020 / 2.717 ms**，而 rank 0 为 **1.792 / 2.429 ms**。两核工作时间不均，较快者会在窗口同步点等待；有些调用的等待落在另一 rank 上，因此这些中位数不能相减作为单个 barrier 的代价。

**计时限制：** `profile_prefill` 在每个 chunk 的 preparation 与消费周围插入时钟，A 的 preparation 调用次数比 T 多，因此插桩版 A/T wall 比值会偏向 T，不能覆盖未插桩的正式 serving 结果。worker 阶段数据用于定位等待与工作分布。原始 [四进程逐层 trace](evidence_serving/) 与 [聚合](serving_profile_summary.json) 可复算。

## 空工作量 barrier 与窗口频率

用与 team core 相同的 `arrived.fetch_add`、`generation.store/load`、`_mm_pause` 算法，在相同 64 个物理核及按物理域排序的两核组队上做空工作量测量。三轮中，折算每 **17 次** barrier 的 worker 中位分别为 **0.00251、0.00235、0.00313 ms**；最高 worker 单轮为 0.0153 ms。它说明正常交接的原子/自旋指令量级远低于真实计算中的等待。空工作量不包含准备/消费、共享数据缓存传输，也不能证明自旋对其它计算完全没有间接影响。源码与收据：[barrier benchmark](barrier_cost.cpp)、[结果](barrier_cost.json)。

独立的 20 ms 调用间隔诊断中，T-W8 的三进程 cold 4K envelope 中位约 **4.30 ms**，critical wait 中位约 **1.16 ms**；T-W16 分别约 **4.17 ms** 和 **1.05 ms**。barrier 数量近乎减半，等待仍处于约 1 ms 量级。未插桩的固定实现 8K serving 中，W8→W16 的 prefill-kernel 三组配对为 **1.031、0.963、0.945×**，几何平均 **0.979×**，没有稳定正收益；本轮 kernel 最大 A/A 为 W8 **27.1%**、W16 **6.5%**，不满足 5% 正式门槛。W16 还把每 head 的共享准备缓冲加倍，故这项窗口干预不能单独定量归因自旋指令。原始 [W8/W16 serving](evidence_window/) 与 [聚合](window_summary.json) 在此目录。

## 对方案文档的修正

[原方案](../../cache_tuning_20261111/INTRA_HEAD_PARALLEL_PROPOSAL_CN.md) 正确识别了共享 preparation 能减少重复 CPU 工作，也实现了局部 barrier 和双缓冲。其约 1.4× 依据来自连续调用的独立 core；把小的 **worker 总等待占比**外推为真实 serving 的小 **critical-path 等待**并不成立。当前可确认的 T 性能限制是跨核共享产生的窗口依赖与两核阶段耗时不均；具体为何未插桩的 A/T serving 几乎持平，还不能单一归因给 barrier、缓存、频率或调度。

因此在新的性能论证里，应把 **head 内 value 维度双核并行**与**共享 preparation + W8 barrier**分开消融。后者目前没有通过真实 serving 的增量收益验收，不应以“额外约 1.17×”写入论文贡献。若继续优化 T，应先针对 rank 间准备/消费的实际不均衡设计与验证，而不是仅替换自旋原语或扩大窗口。
