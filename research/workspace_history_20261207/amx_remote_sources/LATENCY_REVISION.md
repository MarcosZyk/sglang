# 原始 latency 与 96 核扩展性

本轮将 absolute latency 作为 evaluation 的主要观察量，speedup 作为同核数 baseline 相对收益的补充。主论文的核数扩展图改成毫秒曲线，并列出所有五种核数的数值；complete KDA core 与完整 trained layer 的表也改成 candidate / baseline 毫秒。

| 物理核数 | Direct64 outgoing GM (ms) | AMX-Mat-best GM (ms) | CPU envelope GM (ms) |
|---:|---:|---:|---:|
| 32 | 0.910 | 1.171 | 1.134 |
| 48 | 0.703 | 0.877 | 0.841 |
| 64 | 0.748 | 0.881 | 0.851 |
| 80 | 0.790 | 0.960 | 0.909 |
| 96 | 0.633 | 0.685 | 0.662 |

上表为原始 primary campaign 的 H=96、七种图像 workload 的 GM，每个 workload 先取三次 process median 的中位数。32→96 核的 Direct64 latency 下降约 30.4%，CPU envelope 下降约 41.6%。因此，96 核相对收益小，不表示 outgoing kernel 的绝对性能下降。48／64／80 核间仍有非单调结果，需要保留。

完整 layer 的结果不同：三个主图像 case 的 policy latency GM 从 32 核 304.8 ms 增至 96 核 390.1 ms。不能用 outgoing 的扩展性代替完整 layer 或模型的扩展性。附录保留逐 workload latency、process 范围以及所有负结果。

## 原始数据位置

- [73,227 个原始计时窗口](../../reports/kda_system/primary_latency_windows.csv)：每个值直接复制对应原始 JSON 的 window latency，不从 speedup 或 median 重建。
- [10,461 个 process median](../../reports/kda_system/primary_latency_medians.csv)：同时给出 window min/max。
- [逐 process 候选／基线与选中实现](../../reports/kda_system/system_evaluation_cells.csv)。
- [新的核数扩展图](../../paper/generated/evaluation_scaling.pdf)。
- [当前论文](../../paper/main.pdf)。

CSV 明确标记 campaign、源文件、workload、核数、heads、replicate、ISA、variant。Primary operator、primary layer、posthoc layer 与 matched C64 layer 分开标记。全部原始 JSON 文件仍保留。

Latency 是独立汇总各 process 的绝对时间，原先 speedup 是逐 process 配对比值的中位数再跨 case 取 GM。这两种聚合的商未必相等，尤其 near-1 的 layer 收益；具体解释需看 process 原值和范围，而不是把微小汇总差异当作稳健收益。

## 96 核诊断

完成一个单独冻结的 posthoc campaign：B1/T1024 与 B4/T256-each，H=24/96，32/48/64/80/96 核，三次 process、两种 ISA，共 30 个 process、14,400 个 uninstrumented 计时窗口。另有 1,680 个插桩窗口。它们不替换或合并 primary 数据。

1. **任务分配有台阶。** B1/H96 的实际任务 worker 数依次是 32/48/48/48/96；64 和 80 核配置仍是 48 个 callback、每个处理两个 head。B4/H96 的 worker 数为 32/48/64/77/96。H24/B1 只有 24 个独立任务，增加 nominal workers 并不会增加 head 并行度。
2. **高并发下 direct producer 的 elapsed work 增长。** B4/H96、固定 C64 下，scan/gather 两项的 per-task 时间合计从约 62.3 μs 增至 111.6 μs。插桩成本已经与原始 kernel timing 分开；这些数字不是 critical-path share，也不是 bandwidth/LFB 饱和的证明。
3. **公共成本和控制路径也必须保留。** Scratch、zero-fill、state decay、release 和调度仍存在。Materialized 的 product helper 包含 BF16 conversion/packing，不能把它与 direct 的裸 BRGEMM phase 当成纯 matmul 对比。

下一轮候选干预是细化任务分配、outgoing-only scratch 生命周期，以及 delta gather/producer locality；硬件瓶颈归因还需要 counters 或控制变量实验。本轮不计入任何尚未实现的优化收益。

[诊断的 latency 与 phase 明细](../../reports/kda_system/scaling_diagnostic/RESULTS.md)；[诊断 audit](../../reports/kda_system/scaling_diagnostic/audit.json)；[原始 latency audit](../../reports/kda_system/latency_audit.json)。

## 复现

所有命令在 Docker 内运行。已有数据只重建论文时，运行 `finish_balanced_paper.py`，它顺序重建诊断 summary、primary summary、raw latency exports、论文和 audits，不重新 benchmark。

从 fresh artifact copy 重做诊断时，按 [完整复现指南](BALANCED_REPRODUCE.md) 先准备 native traces 和 published kernel，再在 balanced container 运行 `reproduce.py --phase diagnosis`。该 phase 会覆盖其自己的 posthoc 文件，不改 primary raw 文件。`--phase report` 消费已完成的原始数据。不要重跑一次性 prose migration 脚本作为构建入口。
