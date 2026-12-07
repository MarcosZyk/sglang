# A3B 4K：单 head 双核的 latency breakdown（2026-11-30）

## 七项正式指标

本轮仅为 B1/T4096/H32/D128、C32 的 **recurrent core-only** 诊断，没有经过真实 SGLang KDA layer 或 serving 路径，因此不能将这里的计时填作正式 prefill-kernel 等指标。

| prefill-kernel | prefill-KDA-layer | e2e-prefill | decode-kernel | decode-KDA-layer | e2e-decode | e2e-total |
|---|---|---|---|---|---|---|
| N/A | N/A | N/A | N/A | N/A | N/A | N/A |

## 对照与计时边界

主对照使用**同一份** `split_head_tuned.inc`：value_rows=128 为每 head 一个 owner，value_rows=64 为每 head 两个 owner。两个版本完全相同的准备、系数和更新代码只改变 value 行数与任务数。另用当前 `kda_cache_vecnorm.reference` 做原始 baseline 交叉校验。输入为训练后 A3B layer0 的 4096-token trace，零初始 FP32 state，32 heads，64 个均衡绑定的物理核，amx-a3b-bench Docker 镜像 digest `sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`。

单独构建 `kda_headsplit_profile`，在每个 worker 内按 13 个阶段打点；原始 baseline 额外打点把 weighted-key 与 delta-pack 拆开。profile 与非 profile 库、单 owner 与双 owner 的输出及最终 state 均逐位相同。三个新进程各 10 个随机顺序的配对窗口；每窗口对单 owner 做两次 A/A，对双 owner 做一次。整次 operator 调用的 envelope 包括分配、调度、worker 和收尾；下表的阶段计时取**完成最晚的 worker**，不同 worker 的 CPU 服务量另行求和。阶段打点本身会影响延迟，因此阶段时钟只用于归因。

## 结果

之前未插桩的 3 进程探索对当前原始单 owner baseline 测得 **4.805–4.913 ms**，双 owner 为 **3.821–3.855 ms**，配对几何平均 **1.263×**；等效忙核约从 28.4–28.6 增至 52.9–55.4。该数仍属探索性，原实验 baseline A/A 最大偏差 26.9%。

本次同代码 profile 对照的 30 个窗口中位数如下。括号内是占该版本关键 worker 阶段总和的比例。

| 关键 worker 阶段 | 128-value 单 owner | 64-value 双 owner | 变化 |
|---|---:|---:|---:|
| 重复执行：Q/K 归一化、gate、incoming operand、F/L 系数、weighted key | 2.060 ms (40.3%) | 2.179 ms (52.3%) | +0.119 ms |
| 按 value 分摊：state pack、AMX GEMM、三角求解、readout、state 更新 | 3.029 ms (59.3%) | 1.932 ms (46.3%) | −1.097 ms |
| **关键 worker 阶段合计（含 scratch）** | **5.112 ms** | **4.170 ms** | **−0.942 ms** |
| operator envelope（含调度） | 5.599 ms | 4.754 ms | −0.845 ms |

各阶段关键 worker 的中位数。阶段中位数分别计算，逐行相加不严格等于“合计”的中位数。

| 阶段 | 单 owner | 双 owner | 直接观察 |
|---|---:|---:|---|
| Q/K norm + gate exp | 0.921 | 1.055 | 两个 owner 重复，单 owner 也变慢 |
| incoming operand | 0.176 | 0.146 | 两个 owner 重复 |
| F/L coefficients + BF16 | 0.899 | 0.933 | 两个 owner 重复 |
| weighted key | 0.063 | 0.064 | 两个 owner 重复 |
| state pack | 0.447 | 0.263 | 缩短 1.70× |
| incoming AMX GEMM | 0.759 | 0.503 | 缩短 1.51× |
| triangular solve | 0.445 | 0.316 | 缩短 1.41× |
| delta pack + readout GEMM | 0.298 | 0.181 | 缩短 1.65× |
| BF16 output store | 0.201 | 0.127 | 缩短 1.58× |
| outgoing delta pack | 0.160 | 0.077 | 缩短 2.08× |
| FP32 state decay | 0.242 | 0.167 | 缩短 1.45× |
| outgoing AMX GEMM | 0.455 | 0.312 | 缩短 1.46× |

单位均为 ms。双 owner 路径确实把 state/GEMM 等 value 相关的关键路径缩短，但大部分阶段未能理想对半。尤其两个 AMX GEMM 的 64-value 小面板分别只得到约 1.5× 和 1.46× 的单 worker 缩短；这说明需要额外调查小面板调用、pack 和硬件效率，不能仅从阶段时钟断言某一个微架构原因。

从**所有 worker 阶段求和**看，重复准备从 58.85 增至 121.49 ms（2.06×），按 value 分摊的部分仍从 88.92 增至 108.97 ms（1.23×）。合计从 147.80 增至 230.72 ms（1.56×），与进程 CPU 时间 152.03→233.95 ms 一致。新增约 83 ms 阶段服务量中，约 63 ms（约 76%）来自重复的 Q/K、F/L 等准备，约 20 ms（约 24%）来自 value 路径未按比例缩减。实际活跃 CPU ID 从 32 增至 64。

这解释了为什么收益远小于 2×：对当前**每个 owner 都完整准备、每 head 按 chunk 串行**的执行方式，即使 value 部分在单 worker 上恰好减半，阶段模型也只有 `(2.060+3.029)/(2.060+3.029/2)≈1.42×`；实际双 owner 的准备约 2.179 ms，value 路径约 1.932 ms，因而更低。要接近 1.6×，必须避免一部分准备重复，并改善 64-value AMX 小面板效率；简单增加 owner 数不足以达到目标。此前全局共享准备加 barrier 的版本反而回退，因此共享必须采用更细的局部生产/消费方式。

## 可信度与复现

本次 profile A/A 的 envelope 偏差中位数为 **11.6%**，最大 **120.1%**，仅 5/30 窗口达到项目 5% 门槛；主机没有 CPU isolation。单窗口的绝对延迟与 profile 版 1.20× 中位配对比值**不能作为论文收益**。三个进程的单 owner / 双 owner 进程 CPU 中位数接近，逐位校验全部通过，阶段服务量也与进程 CPU 时间相合，因此“重复准备约占新增服务量四分之三”适合指导下一步设计，但精确毫秒值仍需低噪声复测。计时后 `amx-explore` 已恢复。

本次源代码位于同目录的 `split_head_profile.inc`、`build_profile.py`、`profile_headsplit_control_4k.py`、`analyze_profile_control.py`；原始 3 进程 JSON（gzip 压缩）在 [evidence/profile_control](evidence/profile_control)，原始 baseline 对照在 [evidence/profile](evidence/profile)。普通实现基于 Git commit `4bc0e30880cf73e7f6073350c86c04d6e7adaff7`，trace SHA256 `4f7173a9c05aaf3a9b628816da8ecc20502eeff62f47b80fb9d7d9f76c6fe01d`，profile binary SHA256 `8b19e5f1811573bf8e2ef6dffb10e9628a4b353f26cbe13f07f987ee3b7b9cf7`。
