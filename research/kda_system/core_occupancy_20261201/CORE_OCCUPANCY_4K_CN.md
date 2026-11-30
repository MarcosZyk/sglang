# A3B 4K KDA recurrent core：baseline 与 AMX 的实际核占用

## 测量范围和方法

本实验只测 **prefill recurrent core 的一次 4K 调用**，输入为训练后 A3B layer 0 的真实数值 trace：B=1、H=32、D=128。它调用 V2 serving 实际路由的两个函数：baseline V7 `core_prefill_prefix`（C64）和 AMX `kda_cache_vecnorm::reference`（C32、mode 7、tune 447）。两条路径每次从同一个零 FP32 state 开始；baseline 的 chunk prefix 在计时前准备。两份 core 二进制的 SHA-256 与 V2 真实 serving 记录中的依赖完全一致。输出和 state 对照 NRMS 分别为 0.003338 和 0.003656。

在 `amx-a3b-bench` Docker 中绑定 64 个不同的物理核（每核一个 SMT 线程，按三个用户指定的 CPU 组均衡）。`amx-explore` 在测量时暂停；使用共享 pipeline lock、原有 activation pool。三个独立 Python 进程，各做 12 个随机顺序 A/A 窗口；每 arm 在正式调用前额外预热。正式窗口共 72 次 baseline、72 次 AMX 调用，pool miss 没有增加。

用 `CLOCK_PROCESS_CPUTIME_ID` 与墙钟分别包住同一次 C++ core 调用，**平均忙核数 = 进程 CPU 时间 / 墙钟时间**。这是 CPU 被调度运行的平均并发度，不代表 AVX-512 或 AMX 执行单元的峰值利用率。前后读取每线程 `/proc/self/task/*/schedstat` 和 CPU affinity，核查有多少被绑定的 worker 实际获得 CPU 时间。线程活跃阈值为一次调用中 0.1 ms。线程快照在计时区间外；线程占比用于核查任务分布，平均忙核数以进程 CPU 时间为准。

## 结果

下表每行是一个独立进程内 24 次同 arm 调用的中位数。CPU 时间为所有线程累计，故可以超过墙钟时间。

| 进程 | arm | 墙钟 | 进程 CPU 时间 | 平均忙核数 | 活跃绑定 worker | CPU 时间最多的 32 个 worker 占比 |
|---:|---|---:|---:|---:|---:|---:|
| 0 | baseline V7 | 12.97 ms | 679.42 ms | 51.97 | 64/64 | 52.05% |
| 0 | AMX 向量归约 | 5.22 ms | 146.37 ms | 28.16 | 中位 33/64 | 98.50% |
| 1 | baseline V7 | 13.53 ms | 683.85 ms | 51.29 | 64/64 | 52.01% |
| 1 | AMX 向量归约 | 5.20 ms | 147.38 ms | 28.51 | 中位 32.5/64 | 98.48% |
| 2 | baseline V7 | 16.85 ms | 697.84 ms | 41.51 | 64/64 | 52.29% |
| 2 | AMX 向量归约 | 5.29 ms | 148.87 ms | 28.40 | 中位 32.5/64 | 98.55% |

**实际并行度：**baseline 的 64 个绑定 worker 在每次采样中都获得超过 0.1 ms 的 CPU 时间，而且后 32 个 worker 合计消耗约 48% 的线程 CPU 时间。它确实把任务分给了 64 个核，但平均并发只有约 41–52 核。AMX 的 recurrent loop 只有 32 个 request/head owner；CPU 时间的约 98.5% 集中在 32 个 worker。额外少量活跃线程来自 core 函数内 `at::zeros` 初始化输出张量，不能解读为 33–49 个 head owner。

**CPU 工作量：**baseline 一次调用累计消耗约 0.68–0.70 CPU 秒，AMX 约 0.146–0.149 CPU 秒。AMX 用更少的同时活跃核心，也明显减少了所需 CPU 服务时间。这里的 CPU 时间包含缓存等待时仍被调度运行的时间，不等于 FLOPs。

**波动：**进程 2 的 baseline CPU 时间与前两个进程接近，但墙钟从约 13 ms 增至约 17 ms，使平均忙核数降到约 41。baseline 的每 worker 中位调度片段约 16 个，AMX 为 3–4 个，与 baseline 多次分阶段 `parallel_for` 相符。绑定 worker 的 runqueue 等待总和中位数只有 0.03–0.06 ms（baseline），没有持续 CPU 排队的证据；仍不能仅凭这些记录确定额外墙钟时间来自哪个 barrier、线程唤醒或其他阻塞。该诊断的同 arm A/A 最大偏差仍为 baseline 4.17%–42.97%、AMX 23.36%–31.75%，**不把这些墙钟中位数作为正式加速比**。

原始记录：[进程 0](evidence/occupancy_4k_rep0.json.gz)、[进程 1](evidence/occupancy_4k_rep1.json.gz)、[进程 2](evidence/occupancy_4k_rep2.json.gz)；[汇总 JSON](evidence/summary_4k.json)。复现：[测量脚本](measure_4k.py)、[汇总脚本](analyze_4k.py)。
