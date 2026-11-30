# A3B 关闭 SGLang chunked prefill：8K–64K 单次 prefill 对照

## 回答

在本次 **B=1、H=32、64 核绑定**的真实 A3B serving 路径里，把 SGLang `chunked_prefill_size` 设为 `-1` 后，8K、16K、32K、64K 都确认只执行**一次 EXTEND forward**。GPU-flow V7 baseline 在四个长度的 recurrent core 均比 AMX C32 慢约 **2.28–2.55 倍**，64K 仍没有反超。端到端 prefill 的 AMX 收益为约 8%–17%，随长度并不单调。

加长 T 增加的是每个 head 依次处理的 chunk 数，并没有增加独立的 request/head 数；A3B 单请求仍只有 32 个 head。baseline 在 4K 时已让 64 个 worker 参与，长输入不能再额外激活新的核心。它保留的全局中间结果和分阶段工作也随 T 增长。C64 baseline 的 `Work` 容量由 4K 的约 296 MiB 线性增长到 64K 的约 **4.625 GiB**；AMX 每个 head owner 的局部 scratch 随 T 保持约 170.5 KiB（C32），另有 64 KiB FP32 state。这是源码容量估算，并非实测 DRAM 流量。

## 实验设置与有效性

沿用 V2 真实 SGLang A3B serving 集成：baseline = GPU-flow V7 C64，AMX = `kda_cache_vecnorm` C32/mode 7/tune 447；input projection、output projection、MoE 和四阶段 KDA operator 都实际执行。关闭 SGLang chunked prefill：`--chunked-prefill-size -1`；分别用单次 prefill 上限 32K 与 64K 启动服务。每个请求返回 1 token，故端到端总时间基本等于 TTFT，没有单独 decode forward。输入来自同一记录的 A3B 文本 token 序列，循环续接到目标长度；同长度两 arm 的 input IDs 完全相同。禁用 radix cache，`cached_tokens=0`。

8K/16K/32K 在一个服务进程运行，64K 在另一个服务进程运行。每档先做 baseline/AMX warmup，再做 3 组 baseline→AMX→baseline。选定 KDA layer 1 的 trace 对全部 36 个正式请求逐一确认：`tokens=T`、`extend_prefix_lens_cpu=[0]`、一次 KDA operator 调用、一次正确的 AMX MoE 调用、激活池 miss 增量为 0。每档内 baseline 与 AMX 的首个输出 token 均相同。仅为允许长 forward，实验扩大了 MoE workspace 与激活池上限，并把 profile 的 4K 容量检查改为由环境变量指定；KDA core 二进制和 V2 算子不变。`amx-explore` 测量时暂停并在结束后恢复。

下表的绝对值是 6 次 baseline 和 3 次 AMX 正式请求各自的中位数；加速比则对每组取“两次 baseline 均值 / 中间 AMX”，再取三组中位数。由于两种汇总顺序不同，绝对值直接相除不一定等于配对加速比。

| 输入长度 | prefill-kernel：baseline → AMX | prefill-KDA-layer：baseline → AMX | e2e-prefill：baseline → AMX |
|---:|---:|---:|---:|
| 8K | 24.90 → 11.16 ms，**2.28×** | 89.80 → 74.96 ms，**1.22×** | 2458 → 2188 ms，**1.12×** |
| 16K | 47.91 → 20.02 ms，**2.47×** | 169.38 → 133.94 ms，**1.26×** | 5212 → 4597 ms，**1.17×** |
| 32K | 100.35 → 42.16 ms，**2.40×** | 321.63 → 262.78 ms，**1.21×** | 12625 → 11419 ms，**1.11×** |
| 64K | 197.58 → 79.30 ms，**2.55×** | 628.94 → 498.23 ms，**1.28×** | 34230 → 31739 ms，**1.08×** |

既定七指标中，**e2e-total** 与本表 e2e-prefill 仅相差约 0.1 ms，配对加速比相同；**decode-kernel、decode-KDA-layer、e2e-decode** 本次没有采样，因为每个请求只生成首个 token。

| 输入长度 | baseline 同组 A/A 最大偏差：kernel | KDA layer | e2e-prefill |
|---:|---:|---:|---:|
| 8K | 31.20% | 15.34% | 4.63% |
| 16K | 50.90% | 21.49% | 15.68% |
| 32K | 7.11% | 6.99% | 8.52% |
| 64K | 11.42% | 8.40% | 1.17% |

kernel/layer 的 A/A 均未通过既定 **5%** 门槛，所以这些局部加速比是方向一致的探索性结果；端到端仅 8K 和 64K 的 A/A 通过该门槛。64K 三组端到端配对比分别落在 1.074–1.082×，方向稳定。不能把单次选定层的 profile 当作所有层的精确加总，也不能由这些墙钟记录单独认定是 L2 miss、DRAM 带宽或 barrier 中哪一项主导。

## 对“更长时 64 核应当追回来”的解释

从 8K 到 64K，输入长度增长 8 倍，baseline core 中位数约增长 7.9 倍（24.90→197.58 ms），AMX core 约增长 7.1 倍（11.16→79.30 ms）；没有出现 baseline 随 T 增长而相对更快的趋势。两个实现的主要循环都随 chunk 数近似线性增长。baseline 的 64 核并行度在较短长度已被调用，延长单个 head 的依赖链不会提供第 65 个独立计算域，却继续增加 full inverse、全局 U/Z/Delta/state snapshot 与独立 readout 所需的工作和数据传递。

64K 的端到端收益只有约 8%，因为 KDA recurrent core 只是模型总 prefill 的一部分；这一点不改变 core 层面约 2.5× 的观察。该结论只覆盖 A3B、单请求、H=32、最长 64K 的当前 CPU 实现；更多并发请求或不同 head 数可能改变并行度与相对性能。

复现脚本：[8K–32K serving](serve_unchunked_long.py)、[64K serving](serve_unchunked_64k.py)、[分析](analyze_unchunked_long.py)、对应的 Docker host wrapper。原始请求状态、逐次 layer trace、启动参数、脚本与二进制哈希：[8K–32K](evidence/a3b_unchunked_long_20261130T052354Z/)；[64K](evidence/a3b_unchunked_long_20261130T053042Z/)。
