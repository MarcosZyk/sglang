# prefill gate/β 预分配修复：v4 诊断结果

最新完整层级耗时分解见 [latency breakdown](LATENCY_BREAKDOWN_CN.md)。

## 七指标视角

本轮是 gate/β 内部阶段诊断。A3B 为 Kimi-Linear-48B-A3B-Instruct 的 decoder layer1，B1、1,286-token prefill；K3 为 moonshotai/Kimi-K3 的 dense layer0，B1、1,024-token prefill。v3 已预分配 gated RMSNorm，v4 进一步让 gate/β 共用其两块完整 FP32 工作区。下表按项目固定七指标顺序列出本轮有的观测；**它不是正式七指标收益实验**。

| 指标 | A3B v3 → v4 | K3 v3 → v4 |
|---|---:|---:|
| prefill-kernel（recurrence core） | 2.72 → 2.71 ms；两个独立服务进程，配对收益 N/A | 4.28 → 4.28 ms；单进程 5 对，几何平均比 0.944×，范围 0.798–1.023× |
| prefill-KDA-layer（完整层） | 59.41 → 43.11 ms；各 6 轮、分属两个服务进程，配对收益 N/A | 669.18 → 642.97 ms；单进程 5 对，几何平均比 1.029×，范围 0.958–1.086× |
| e2e-prefill | N/A：本轮未跑完整请求收益实验 | N/A：单层 harness |
| decode-kernel | N/A：未采样 decode | N/A：未采样 decode |
| decode-KDA-layer | N/A：未采样 decode | N/A：未采样 decode |
| e2e-decode | N/A：未采样 decode | N/A：未采样 decode |
| e2e-total | N/A：本轮未跑完整请求收益实验 | N/A：单层 harness |

A3B 的 v3/v4 来自不同时间的模型加载，且宿主 CPU 不独占；上表层耗时只是诊断变化，不能当作配对加速比。K3 虽在同一进程交错采样，只有一个进程，且完整层 5 对中有 2 对没有改善。完整层收益仍需正式重复进程/A/A 实验确认。

## gate/β 与 operator 定位

| 诊断边界 | A3B v3 → v4，中位数 ms | K3 v3 → v4，中位数 ms |
|---|---:|---:|
| gate/β | **7.68 → 0.44** | **22.92 → 1.56**（同进程 7 对 operator） |
| 统一 operator wall | 26.14 → 12.58 | 66.89 → 41.72（同进程 7 对） |
| 短卷积 | 10.06 → 8.37 | 24.15 → 29.17 |
| recurrence core | 2.72 → 2.71 | 4.46 → 4.80 |
| gated RMSNorm | 0.99 → 1.07 | 3.08 → 3.30 |
| operator wall 减五段 C++ 时钟（逐轮求差再取中位数） | 4.48 → 0.04 | 3.40 → 3.90 |

K3 gate/β 的 7 对采样几何平均比为 **15.82×**，operator wall 为 **1.56×**。K3 完整层内的 gate/β 中位数也从 33.38 ms 降到 1.57 ms，统一 operator 从 81.97 ms 降到 45.67 ms。A3B 的 MoE 中位数基本稳定（24.86 → 25.16 ms），recurrence core 也基本不变。这里修的是 gate 生成的 FP32 全张量临时结果、重复分配与释放；不是 recurrence 算术提速。A3B 的未归因 operator 时间也明显收缩，与临时张量生命周期缩短一致；K3 此项没有稳定改善。没有单独的 allocator counter，故不把未归因时间全部断言为释放成本。

v4 在 model forward 前预留和预触页。A3B 容量 40.52 MiB，首次 warmup 扩容 5.64 ms，正式采样的容量检查中位数约 0.023 ms；K3 容量 96.80 MiB，首次预留 8.92 ms。这些一次性成本不在层的 gate/β 时钟内，应计入首次请求总时延。

## 正确性与边界

- Docker 内的 10 个 prefill 用例覆盖两种 core、A3B B1/B4、prefix、W3/W4 与两种 gate 公式；operator 输出、卷积状态、KDA 状态均与分阶段参考实现逐位一致。
- K3 真实权重下，v3/v4 operator 输出及两类状态逐位一致；完整层输出也逐位相同，并满足独立 oracle 的 normalized RMS error 0.00379。
- A3B 实际服务的 6 条正式 trace 均为 `EXTEND`，每条只调用选定层 operator 一次，没有 decode trace；六次输出 token 哈希与 v3 的六次结果完全相同。
- 64 个核心按相同亲和设置运行；宿主机没有 CPU 隔离。A3B 有 2 次 warmup、6 次正式采样；K3 有 7 对 operator 和 5 对完整层交错采样。所有计时均为阶段插桩诊断，不能替代无插桩七指标收益实验。

源码 SHA256 `b3ec59b5b6247e759f701f6ce2bb9608eb6f9cd84de33e04e376806286f11654`，二进制 SHA256 `fe9719bfb57ee5b0074d7380c83fc29343a9fe02f2cbee21ee3cbd5ed99c5897`，Docker 镜像 digest `sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`。A3B model revision `e1df551a447157d4658b573f9a695d57658590e9`；K3 revision `f831ab66814297da540d832a5235f8e904f29d06`。

原始数据：[A3B v4 trace](a3b_prefill_layer_v4/layer_trace.jsonl)、[A3B v4 状态](a3b_prefill_layer_v4/status.json)、[K3 配对窗口](k3_layer_paired_v4.json)、[10 用例校验](validation_v4.json)。历史 v3 数据见 [前轮 layer 报告](../gated_norm_prealloc_20261128/layer_breakdown_v3/REPORT_CN.md)。
