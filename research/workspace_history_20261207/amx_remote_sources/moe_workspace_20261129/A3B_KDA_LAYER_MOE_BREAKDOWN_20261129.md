# A3B KDA layer 与 MoE kernel latency breakdown（2026-11-29）

## 口径

A3B 真实 SGLang serving，decoder layer1，batch 1、输入 1024 token、输出 1 token、64 个物理核，禁用 radix cache。**Layer 表**来自工作区优化的正式配对实验：3 次独立模型加载，每次 6 组 A1–B–A2；每组原版取 A1/A2 均值，表中毫秒数是三个进程均值的中位数。共享 CPU 没有隔离。

**MoE kernel 内部分段表**来自单独一次模型加载、6 组 A1–B–A2 的诊断实验。诊断 clone 将“每次分配”和“复用预留缓冲”放在同一份编译的 C++ 实现里，仅切换缓冲所有权并加入分段时钟；选中层使用此 clone，其余层继续走原实验路径。诊断表是这 6 组的均值；它与三进程 Layer 表的绝对时延不能直接相减或拼成一个总和。

两组实验全部为 prefill `EXTEND`，输出 ID 均为 `[11]`。小规模 BF16 验证中，诊断 clone 的两个分支、正式原版和工作区候选输出逐位一致。每次选中层调用一次 KDA operator 和一次 routed MoE。

## 七指标定位

| 指标 | 原版 ms | 工作区复用 ms | 配对加速比 |
| --- | ---: | ---: | ---: |
| prefill-kernel（KDA recurrence） | 3.655 | 3.785 | 0.986× |
| prefill-KDA-layer（完整 decoder layer） | 38.309 | 23.111 | 1.640× |
| e2e-prefill | 937.078 | 629.195 | 1.516× |
| decode-kernel | N/A | N/A | 未采样 |
| decode-KDA-layer | N/A | N/A | 未采样 |
| e2e-decode | N/A | N/A | 仅输出 1 token |
| e2e-total | 937.173 | 629.286 | 1.516× |

三进程配对比值范围：prefill-KDA-layer **1.574–1.767×**，e2e-prefill **1.399–1.673×**。KDA recurrence 未改动。

## 完整 KDA decoder layer

| Inclusive 阶段 | 原版 ms | 工作区复用 ms |
| --- | ---: | ---: |
| attention 边界准备 | 0.078 | 0.080 |
| **KDA attention forward** | **15.391** | **12.956** |
| attention 边界结束 | 0.028 | 0.027 |
| FFN 边界准备 | 0.092 | 0.091 |
| **MoE forward** | **21.573** | **9.895** |
| FFN 边界结束及层内其余 | 0.072 | 0.062 |
| **完整 decoder layer** | **38.309** | **23.111** |

按每个进程内的同一层总时钟计算后再取中位，MoE 占比从 **58.9% 降至 42.8%**，attention 从 **40.4% 升至 56.1%**。表中各行使用独立的跨进程中位数，直接相加可能与总行不完全一致。

### Attention 内部

| 阶段 | 原版 ms | 工作区复用 ms |
| --- | ---: | ---: |
| 输入投影 | 7.703 | 5.827 |
| KDA C++ operator | 6.673 | 6.090 |
| 输出投影 | 0.882 | 0.900 |
| 元数据准备与其余调度 | 0.203 | 0.181 |
| attention forward | 15.391 | 12.956 |

KDA operator 的 C++ 分段为：

| 阶段 | 原版 ms | 工作区复用 ms |
| --- | ---: | ---: |
| prepare | 0.013 | 0.012 |
| 短卷积 | 1.837 | 1.169 |
| gate / beta | 0.386 | 0.349 |
| recurrence core | 3.655 | 3.785 |
| gated RMSNorm | 0.670 | 0.669 |
| operator 其余 | 0.038 | 0.035 |

输入投影、短卷积及其他 attention 代码本轮**没有修改**。它们的观测时延有变化，可能受到前序层内存状态或共享 CPU 波动影响；这里不把差值归因成 MoE 工作区优化的直接收益。三进程中 layer 的 A1/A2 比值为 **0.820–0.996**，局部时钟比 E2E 更容易波动。

### MoE forward 内部

| 阶段 | 原版 ms | 工作区复用 ms |
| --- | ---: | ---: |
| shared experts | 0.940 | 0.917 |
| router projection | 0.094 | 0.095 |
| routing top-k | 0.126 | 0.125 |
| **routed experts 模块** | **20.247** | **8.582** |
| 合并及其他调度 | 0.157 | 0.166 |
| **MoE forward** | **21.573** | **9.895** |

正式三进程实验中的 routed MoE **op wall** 为 **20.114→8.456 ms，2.411×**；MoE forward 为 **2.213×**。因此完整 layer 的主要变化集中在 routed MoE。

## Routed MoE C++ kernel 内部

以下数字只属于单进程分段诊断，不与上面的三进程绝对时钟混用。

| C++ 阶段 | 每次分配 A ms | 工作区复用 B ms | A−B ms |
| --- | ---: | ---: | ---: |
| 入口检查、索引初始化 | 0.041 | 0.040 | 0.001 |
| expert 排序与对齐 | 0.078 | 0.082 | −0.004 |
| 数据工作区准备 | 0.023 | 0.0004 | 0.023 |
| **GEMM1 + 激活** | **8.862** | **5.595** | **3.266** |
| **GEMM2 + 路由权重** | **6.284** | **2.788** | **3.496** |
| top-k 输出归并 | 0.109 | 0.112 | −0.003 |
| 其余 C++ 调度 | 0.005 | 0.003 | 0.001 |
| **函数 return 前** | **15.401** | **8.621** | **6.780** |
| **return 与局部对象析构** | **3.468** | **0.002** | **3.467** |
| **C++ wrapper 总计** | **18.870** | **8.623** | **10.246** |

C++ wrapper 之外，Python/op 派发约 **0.044→0.041 ms**，routed experts 模块外围约 **0.148→0.156 ms**；诊断 run 的 routed experts 模块总计 **19.062→8.820 ms**，MoE forward 总计 **20.455→10.237 ms**。这些外围数值与三进程正式实验的绝对值略有差异。

10.246 ms 的 C++ wrapper 降幅中，GEMM1、GEMM2、return/析构各贡献约 **31.9%、34.1%、33.8%**。候选 B 剩余的 C++ wrapper 时间中，两轮 GEMM 合计约 **97.2%**。六组对照的 A1/A2 均值比：GEMM1 **0.998**、GEMM2 **1.012**、C++ wrapper **0.993**；原版分段稳定。工作区准备的分配调用本身只约 0.023 ms，但大缓冲的生命周期影响了返回阶段和 GEMM 执行期。

两轮 GEMM 的**算法与计算代码未改变**。同一诊断二进制中的 B 分支使用已分配、已触碰、反复复用的缓冲，GEMM 时间随之下降；现有时钟不能进一步区分页映射/首次触碰、NUMA 放置与 cache 效应，不应写成新的 GEMM 算法收益。下一步做 GEMM 优化时，重点应看 GEMM1 与 GEMM2 的真实访存和 AMX 利用率。

## 原始数据与版本

- [正式实验 status](evidence/a3b_ab_20261129T012614Z/status.json)、[三进程 summary](evidence/a3b_ab_20261129T012614Z/summary.json)；每个 `load_0/1/2` 下均有 `layer_trace.jsonl`。
- [诊断 status](evidence/a3b_breakdown_20261129T014132Z/status.json)、[逐阶段 summary](evidence/a3b_breakdown_20261129T014132Z/breakdown_summary.json)、[诊断原始 trace](evidence/a3b_breakdown_20261129T014132Z/load_0/layer_trace.jsonl)、[逐位一致性结果](evidence/a3b_breakdown_20261129T014132Z/test_breakdown_extension.json)。
- [分段构建脚本](build_breakdown_extension.py)、[生成的诊断 MoE C++ 源码](evidence/moe_breakdown.cpp)、[诊断插件](breakdown_plugin/profile_runtime.py)、[分析脚本](analyze_breakdown.py)。
- Docker 镜像 digest：`sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`；A3B 模型 revision：`e1df551a447157d4658b573f9a695d57658590e9`。诊断 C++ 源码 SHA256 `b5f58aa8487bedcb8cdad238f3ada91d82c1d51847bf55f73836847ded695acc`，二进制 SHA256 `9f24180cdaf2800f5a112e0d6e168c3104edc79a5ac37e00f7e54aad53b9a8db`。完整命令和代码哈希在各 status 中。
