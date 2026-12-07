# A3B 第 1 个 KDA decoder layer 耗时剖析

## 测量口径

使用最新统一 C++ operator 的 **AMX 优化 recurrence** 分支，关闭 shadow。在 Docker 内用 SGLang 跑实际 A3B 服务；选第 1 个 KDA decoder layer。每种请求形状先做两轮预热，再做 6 轮测量；每轮生成 32 token。decode 每轮先对 31 个单步 forward 求均值，再对 6 轮取中位数。表中数字单位均为 **ms / 该层一次 forward**。

“整层”指 `KimiDecoderLayer.forward`，包含 KDA attention、边界计算和 MoE。“KDA attention”包含输入投影、统一 operator 与输出投影。B4 prefill 的 4×1286 token 实际拆成 4096-token 首段和 1048-token 续段，两段分别列出。

| 实际执行形状 | 整层 | KDA attention | 统一 operator | MoE | recurrence / 整层 |
|---|---:|---:|---:|---:|---:|
| B1 prefill，1286 token | 72.27 | 47.08（65.4%） | 42.23（58.6%） | 24.72（34.2%） | 2.65（3.6%） |
| B4 prefill 首段，4096 token | 294.00 | 226.19（77.0%） | 164.97（56.2%） | 66.57（22.8%） | 8.03（2.7%） |
| B4 prefill 续段，1048 token | 60.18 | 38.83（65.8%） | 34.78（58.9%） | 20.68（33.7%） | 2.31（3.8%） |
| B1 decode，每请求 1 token | 1.67 | 0.82（48.4%） | 0.29（16.9%） | 0.72（43.6%） | 0.04（2.6%） |
| B4 decode，每请求 1 token | 2.60 | 1.45（56.1%） | 0.62（24.1%） | 0.98（37.6%） | 0.06（2.4%） |

## 整层时间具体花在哪里

下表列出各阶段的**中位数耗时**。各列独立取中位数，四舍五入后不严格相加等于整层时间。“其他”包含序列元数据、operator 入口/返回与临时张量释放、Python 包装及 layer 边界工作；这些部分尚未细分到单一硬件事件。

| 阶段 | B1 prefill 1286 | B4 prefill 4096 | B4 prefill 1048 | B1 decode | B4 decode |
|---|---:|---:|---:|---:|---:|
| 输入投影 | 3.29 | 46.18 | 2.44 | 0.31 | 0.51 |
| 短卷积 | 8.43 | 42.35 | 6.91 | 0.12 | 0.35 |
| gate 与 β | 7.90 | 16.14 | 3.22 | 0.04 | 0.08 |
| KDA recurrence | 2.65 | 8.03 | 2.31 | 0.04 | 0.06 |
| gated RMSNorm | 17.96 | 84.35 | 17.42 | 0.06 | 0.11 |
| 输出投影 | 1.39 | 2.33 | 1.42 | 0.09 | 0.18 |
| MoE / FFN | 24.72 | 66.57 | 20.68 | 0.72 | 0.98 |
| 整层 | **72.27** | **294.00** | **60.18** | **1.67** | **2.60** |

operator 内部，B1 prefill 的 gated RMSNorm 占 42.7%、短卷积占 19.9%、gate/β 占 18.6%、recurrence 占 6.1%。B4 首段分别为 52.6%、25.7%、9.7%、4.8%。B4 decode 则由短卷积占 operator 的 55.6%。MoE 在 B1 prefill 的 24.72 ms 中，routed experts 为 22.92 ms（92.6%）。

**当前判断：** 在这版统一 operator 中，prefill recurrence 已不是整层的主要耗时；gated RMSNorm、短卷积以及 B4 首段的输入投影更值得下一轮细查。现有 gated RMSNorm 是 C++ 内连续调用多个 FP32 ATen 操作的分阶段实现，尚未融合。上述占比反映的是**当前实现**，不能直接解释为 KDA 算法的固有计算比例。

## 未归因时间与稳定性

五段 C++ 计时之外，operator wall clock 还有 B1 prefill 约 5.33 ms、B4 首段约 11.67 ms；B4 首段 attention 包装路径另有约 12.25 ms。计时边界目前无法把这些残差准确拆成 PyTorch dispatch、临时张量释放或调度暂停，因此没有强行归因。

6 轮之间，B1 prefill 整层范围为 71.46–74.05 ms；B4 首段为 271.22–314.38 ms；B4 decode 为 2.56–2.66 ms。宿主 CPU 没有独占隔离；这里是带插桩的诊断 profile，不作为未经插桩的性能收益数据。

完整五组形状的百分比、MoE 子项、各轮样本和原始 trace 见 [PROFILE.md](./PROFILE.md)、[profile_summary.json](./profile_summary.json)、[layer_trace.jsonl](./layer_trace.jsonl) 和 [status.json](./status.json)。模型修订、镜像 digest、启动命令及源码 SHA256 均在 status 中。
