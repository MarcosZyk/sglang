# A3B KDA layer 1 的 prefill 长度扫描（2026-11-29）

> **后续归因修正：**本报告记录默认 allocator 下的原始时钟。细粒度插桩与完整 serving 对照证明，1K 后 recurrence 占比回落主要来自大临时张量的页错误与内存回收；它不是 KDA core 的固有扩展规律。见 [逐步骤扩展检查](SCALING_AUDIT.md)。

## 结论

**层内占比随输入长度明显变化。**同一条长文本的前缀从 128 增至 4096 tokens，routed MoE 从完整层的 **70.1%** 降至 **15.7%**；输入投影从 **5.3%** 升至 **37.2%**。完整 KDA C++ operator 从 **14.3%** 升到约 **30%**，其中 recurrence core 的占比在 1024 tokens 附近最高（**19.1%**），到 4096 tokens 为 **12.1%**。这说明 A3B 的层内瓶颈并非固定在 MoE 或 KDA core 上；长度改变了各阶段的相对权重。

1024→2048 tokens 时输入投影存在显著跃升：中位 **2.25→20.47 ms**。两次独立模型加载都观测到上涨，但 2048 点跨加载差异较大（输入投影中位 **13.35 / 24.70 ms**）。本次计时把 fused QKV/β/f_a/g_a 投影与 f_b/g_b `torch.bmm` 包在同一阶段，没有将跃升进一步归因到某个 GEMM、cache 或调度机制。

## 为什么 recurrence 的占比在 1024 tokens 附近达到峰值

短序列阶段，固定开销较大的 routed MoE 几乎不随长度增加：128→1024 tokens 的逐样本均值为 **8.32→8.52 ms**，而 recurrence 为 **0.80→3.64 ms**。因此 recurrence 在完整层中的占比持续上升。

1024→2048 tokens 时，token 数翻倍，recurrence 的逐样本均值 **3.64→6.68 ms（1.83×）**，但完整层 **19.04→56.04 ms（2.94×）**，占比便从 19.1% 降至 12.1%。用可加的逐样本**均值**分解完整层增加的 **37.00 ms**：输入投影增加 **16.96 ms（45.8%）**，routed MoE 增加 **4.57 ms（12.4%）**，短卷积增加 **3.58 ms（9.7%）**，层内其他增加 **3.95 ms（10.7%）**；recurrence 仅增加 **3.04 ms（8.2%）**。另有 operator 时钟与显式阶段时钟之差增加 2.60 ms（7.0%），目前不能将其归因到具体操作。

2048→4096 tokens 时，recurrence 均值增加 **2.32×**，完整层增加 **2.28×**，所以占比基本持平在 12.1%。当前 core 固定 64-token chunk，测得的 recurrence 每 token 约 3.3–3.8 μs，未观察到 2048 tokens 附近与输入投影相同的时延跃升。后续[逐步骤扩展检查](SCALING_AUDIT.md)把 AMX fused 主投影和 f/g 的 `torch.bmm` 分开计时，并通过页错误计数及 allocator 对照确认：该跃升主要是大张量创建与回收的工程开销，不能归因给 KDA recurrence 的计算规律。

## 实验口径

使用官方 Kimi-Linear-48B-A3B-Instruct，revision `e1df551a447157d4658b573f9a695d57658590e9`；SGLang 0.5.22、PyTorch 2.14.0+cpu、Docker image digest `sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`。目标是第一层 KDA/MoE decoder layer（layer 1）。KDA 使用当前 GPU-flow CPU baseline，MoE 使用已验证的 **BF16 可复用工作区 B**；全部 27 层 prefill 均为相同配置，未使用 INT8。64 个物理核绑定，batch 1，禁用 radix cache，temperature 0，输出 1 token。

输入来自既有冻结 ServeGen 负载 `L_B1_source59002`（原长 6843 tokens，source revision `d70c8b2d5bc45f4b60a146fbc43dc5523f871c8b`）。六个长度 **128、256、512、1024、2048、4096** 都取这一条输入的前缀。服务的 `max-prefill-tokens` 和 `chunked-prefill-size` 均为 4096；trace 核实每条正式样本只有一次目标层 `EXTEND` forward、一次 KDA operator 和一次 routed MoE 调用。

共 **2 次独立模型加载**；每次每个长度 2 次预热，随后 4 轮正式采样，每轮同实现 A1/A2 两次，共每长度 **16 条正式样本**。长度顺序在相邻轮及两次模型加载间反转。A1/A2 是**同一 BF16 工作区实现的波动对照**，本实验不计算跨长度的“加速比”。每个长度的 16 条输出 token ID 全部一致。共享 CPU 没有独占隔离。

## 七组指标

`prefill-kernel` 按项目 [指标合同](../../../KDA_METRIC_CONTRACT.md)仅计 **recurrence core**；完整 KDA C++ operator 另作补充项。`prefill-KDA-layer` 是完整的 selected decoder layer。`e2e-prefill` 为请求到首 token 的 TTFT；`e2e-total` 为请求完成时间。E2E 数字选同长度 16 条请求按 E2E 排序后的中间两条，再对其时钟取均值，保持同一组典型请求的时钟口径。表内单位均为 **ms**，长度间没有 baseline/candidate 配对收益。

| 指标 | 128 | 256 | 512 | 1024 | 2048 | 4096 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| prefill-kernel | 0.79 | 1.08 | 2.13 | 3.62 | 6.49 | 15.37 |
| prefill-KDA-layer | 11.94 | 10.55 | 13.55 | 19.10 | 56.31 | 128.00 |
| e2e-prefill | 266.53 | 240.98 | 329.62 | 476.69 | 1505.97 | 3740.55 |
| decode-kernel | N/A | N/A | N/A | N/A | N/A | N/A |
| decode-KDA-layer | N/A | N/A | N/A | N/A | N/A | N/A |
| e2e-decode | N/A | N/A | N/A | N/A | N/A | N/A |
| e2e-total | 266.61 | 241.04 | 329.70 | 476.76 | 1506.07 | 3740.64 |

只有 1 个输出 token，没有后续 decode forward，故三个 decode 指标不作性能结论。短输入的完整层时延不是严格单调的：128 tokens 为 **11.94 ms**，256 tokens 为 **10.55 ms**，对应 routed MoE 中位耗时 **8.37→5.89 ms**；本次没有记录逐专家路由分布，不能把下降归因到特定 expert 调度原因。

## 完整层的占比

先对**每条样本**用其阶段耗时除以同一条样本的完整层耗时，再在同长度的 16 条样本上取算术平均；因此每行合计为 100%。`MoE 其他`包括 shared expert、router/top-k 与 routed MoE 外围；`层其他`包括 norm/残差边界及 attention 中未单列部分。投影和 MoE 全程使用当前 SGLang CPU/AMX 路径。

| 输入 tokens | 输入投影 | KDA C++ operator | 输出投影 | routed MoE | MoE 其他 | 层其他 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 5.3% | 14.3% | 2.1% | **70.1%** | 4.7% | 3.5% |
| 256 | 11.3% | 20.2% | 3.1% | **55.6%** | 6.1% | 3.6% |
| 512 | 13.0% | 25.1% | 3.6% | **49.0%** | 6.4% | 2.8% |
| 1024 | 12.2% | 29.6% | 4.9% | **44.7%** | 6.2% | 2.4% |
| 2048 | **33.7%** | 27.4% | 4.0% | 23.7% | 3.5% | 7.8% |
| 4096 | **37.2%** | 29.7% | 2.2% | 15.7% | 5.2% | 10.0% |

主要阶段的**中位绝对时延**如下；各阶段分别取中位数，不要求相加等于完整层中位数：

| 输入 tokens | 完整层 | 输入投影 | KDA operator | routed MoE |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 11.94 ms | 0.63 ms | 1.65 ms | 8.37 ms |
| 256 | 10.55 ms | 1.22 ms | 2.14 ms | 5.89 ms |
| 512 | 13.55 ms | 1.86 ms | 3.41 ms | 6.56 ms |
| 1024 | 19.10 ms | 2.25 ms | 5.57 ms | 8.48 ms |
| 2048 | 56.31 ms | 20.47 ms | 15.08 ms | 13.16 ms |
| 4096 | 128.00 ms | 47.50 ms | 37.84 ms | 19.88 ms |

### KDA C++ operator 内部

下表仍以**完整 layer**为分母。最后一列是 operator 墙钟减去四个显式阶段时钟的余量，包含 prepare、未单列工作和计时边界差，**不能直接解释为 Python dispatch 或内存拷贝**。五列合计对应上表 KDA operator 占比。

| 输入 tokens | 短卷积 | gate/beta | recurrence core | gated RMSNorm | operator 余量 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 3.0% | 1.6% | 6.8% | 2.6% | 0.3% |
| 256 | 4.6% | 1.9% | 10.3% | 3.1% | 0.4% |
| 512 | 4.4% | 1.7% | 15.7% | 3.0% | 0.3% |
| 1024 | 4.8% | 1.8% | **19.1%** | 3.5% | 0.2% |
| 2048 | 8.1% | 1.0% | 12.1% | 1.3% | 4.8% |
| 4096 | 7.3% | 1.1% | 12.1% | 3.5% | 5.7% |

## 稳定性与解释边界

相邻同实现 A1/A2 的完整层时延**绝对相对差中位数**依长度为 **3.2%、4.6%、4.2%、2.3%、3.9%、1.4%**。2048-token 输入投影的两次模型加载中位值为 **13.35 / 24.70 ms**，确有跨加载波动；但它们分别明显高于同加载 1024-token 的 **2.02 / 2.67 ms**。4096-token 两次加载为 **45.79 / 48.59 ms**。因此“长序列下投影占比上升”是稳健的定性观察，2048 点的精确占比和跃升原因仍需单独剖析。

这份扫描只改变输入长度，不改变 KDA core、MoE 权重、线程数或 serving 实现。占比下降不表示 routed MoE 的绝对耗时下降：它从 128-token 的 **8.37 ms** 增至 4096-token 的 **19.88 ms**，只是投影与 KDA operator 增长更快。不能仅凭阶段时钟证明 L2 miss、oneDNN 算法切换或 CPU 带宽是投影跃升的根因。

## 数据与复现

- [逐样本时钟、均值占比和 A/A 控制](results/summary.json)、[简表 CSV](results/breakdown.csv)。
- [完整运行 status 与输出检查](evidence/status.json)、[load 0 原始目标层 trace](evidence/load_0_layer_trace.jsonl)、[load 1 原始目标层 trace](evidence/load_1_layer_trace.jsonl)。
- [采样器](run_sweep.py)、[汇总脚本](analyze_sweep.py)。原始服务日志保留在 AMX server 的 `/home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research/reports/kda_system/a3b_length_sweep_20261129/length_sweep_20261129T101443Z/`。
