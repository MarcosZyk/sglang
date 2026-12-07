# KDA 消费阶段数据尺寸分析（2026-12-02）

本次研究边界：单核消费子步骤小测 + A3B layer1 已采集 4096-token 的 recurrence core 回放。全部在 Docker 内执行。不是完整模型 serving；没有修改生产消费实现。

| 指标（按项目合同顺序） | 本轮 |
|---|---|
| prefill-kernel | N/A：本轮没有实际 serving forward / 请求 |
| prefill-KDA-layer | N/A：本轮没有实际 serving forward / 请求 |
| e2e-prefill | N/A：本轮没有实际 serving forward / 请求 |
| decode-kernel | N/A：本轮没有实际 serving forward / 请求 |
| decode-KDA-layer | N/A：本轮没有实际 serving forward / 请求 |
| e2e-decode | N/A：本轮没有实际 serving forward / 请求 |
| e2e-total | N/A：本轮没有实际 serving forward / 请求 |

## 结论

不存在一个对整个消费阶段通用的“饱和 input 字节数”。应区分 C（chunk tokens）、R（每核 value 宽度）、W（预备 chunk 窗口）和 L（总序列 tokens）。C/R 改变单次矩阵形状；W 改变 preparation 与 consume 的交替频率和缓存工作集；L 主要重复有 state 依赖的 chunk。W8 没有把 C32 的 GEMM 合成 C256。

以当前 D128/R64 为中心：C32 是 incoming 在本次扫描中的最高计算率；outgoing 更偏好 C128；readout 在大 C 下计算率更高，但每 token 的运算量也增加；三角求解偏好较小 C。整段消费建议先研究 C32–64，而不能追随单个 GEMM 的峰值直接放大至 C128/256。当前 C32 仍是合理折中；本次没有完整 C64 pipeline，不能宣称它优于 C32。

## 单步尺寸偏好

| 消费步骤 | 形状 / 工作量 | 尺寸取舍 |
|---|---|---|
| state FP32→BF16 transpose/pack | R×128；每 chunk 一次 | 大 C 摊薄每 token 成本；小 R 更利于缓存 |
| incoming AMX GEMM | (2C,R,128) | K 固定且够长；本轮 R64 的 C32 最佳，继续增大 C 没有收益 |
| FP32 三角求解 | C(C−1)R FLOPs + RHS | 每 token 约随 C 增长；R 更宽提供更多独立 FMA 链 |
| delta BF16 pack / transpose | C×R | 多为线性扫描；更依赖布局和 16-lane block 对齐 |
| readout AMX GEMM | (C,R,C) | 大 C 提升短 K 利用率，同时每 token FLOPs=2CR 增长 |
| output BF16 store | C×R；token-major | 线性工作；H32 的行起点 stride8192B 映射同一 L1 set，实际影响取决于交错访问 |
| state decay | R×128；每 chunk 一次 | 大 C 摊薄固定扫描，小 R 更容易驻留 L1 |
| outgoing AMX GEMM | (R,128,C) | C32 的 K 较短；大 C 摊薄调用/FP32 state 累加成本 |

## R64 尺寸小测

CPU8 单物理核，PyTorch/OMP 线程1；C16/32/64/128/256，R32/64/128。每个子步骤预热后，同指针重复约8ms、5个样本；3个新进程。下表是跨进程中位数。GEMM 使用生产 cpublas::brgemm 接口，packing 使用冻结生产 helper；solve1 为保留每行 j 顺序的模板等价实现。分配、Python循环和 release 不在内层时钟内。

| C | incoming GFLOPS | readout GFLOPS | outgoing GFLOPS | solve ns/token | state pack ns/token |
|---:|---:|---:|---:|---:|---:|
| 16 | 1183 | 266 | 480 | 13.20 | 82.99 |
| 32 | 1311 | 620 | 623 | 22.38 | 41.51 |
| 64 | 1051 | 885 | 930 | 43.03 | 20.81 |
| 128 | 1072 | 861 | 1133 | 87.11 | 10.38 |
| 256 | 1086 | 1205 | 871 | 188.98 | 5.20 |

| C | incoming ns/token | readout ns/token | outgoing ns/token |
|---:|---:|---:|---:|
| 16 | 27.69 | 7.70 | 34.15 |
| 32 | 25.00 | 6.60 | 26.28 |
| 64 | 31.18 | 9.26 | 17.62 |
| 128 | 30.56 | 19.03 | 14.46 |
| 256 | 30.17 | 27.20 | 18.81 |

GFLOPS 高不等于 token/s 高。例如 C32→C128 时，outgoing 每 token 时间减少，而 readout 与 solve 每 token 时间增加。近似每 token 成本可写为 a/C+b+cC：state pack/decay 与固定调用成本进入 a/C，token-state GEMM 的线性工作进入 b，solve/readout 的二次工作进入 cC。缓存和 backend blocking 使参数并非常数，因此 sqrt(a/c) 只能作为局部模型。不能把每个独立热缓存小测的时间直接相加作为真实 pipeline wall time；preparation 的二次成本也没有包含在这里。

## 工作集与缓存

实机：Intel(R) Xeon(R) 6982P-C；L1D48KiB（64sets×12ways×64B），L2 2MiB/core。以下为 operands 的物理存储 footprint，非精确缓存命中率或实际总流量。

| C32/R64 步骤 | 主要数据 | footprint |
|---|---|---:|
| state pack | FP32 state32KiB + BF16 packed16KiB | 48KiB |
| incoming | rb16KiB + packed state16KiB + FP32 inter16KiB | 48KiB |
| solve reusable core | A4KiB + delta8KiB；另有 inter/V streams | 12KiB + streams |
| readout | coeff BF16 2KiB + delta BF16 4KiB + FP32 out8KiB | 14KiB |
| outgoing | delta BF16 4KiB + weighted K8KiB + FP32 state32KiB | 44KiB |

C32/R64 的 value 有效输入仅4KiB/chunk，但消费需要 state 和 prepared operands，因此有效工作集大得多。incoming 在 C64 时为80KiB，在 C128 时为144KiB。只看 original V bytes 不能判断计算饱和。

R128 可给 solve 8条独立 ZMM FMA 链，R64 给4条，R32给2条；若仅示例假设 FMA latency4周期、issue2/周期，约8条独立链才能填满计算端口。这是执行模型，不是本机绝对峰值测量。R128 的 FP32 state64KiB + BF16 state32KiB 明显超过 L1D，packing/decay 的偏好与 solve 的 ILP 偏好相反。实际 solve 还有 load/broadcast、行依赖和循环开销。

C32 state decay 小测：R64 8.08 ns/token，R128 40.73 ns/token。扩大一倍 value 不保证只扩大一倍时间；这里的现象符合 L1/L2 工作集差异，但未用 PMU 独立确证。

当前 delta 的 leading dimension 是 R，不能照搬旧 stride128 的 cache conflict 结论。H32 token-major 的 V/output 行起点相差8192B，在64组L1中映射到相同 set 起点；布局、地址对齐、交错访问也影响效率。容量够用不保证没有 set conflict。

## 私有窗口 W 扫描

修正 buffer 复用后的 kda_head_reuse，C32/R64，pv2，64物理核；A1 为 private mode1，W1/2/4/8/16 为 private mode2。每进程每窗口8组随机顺序的 A1/candidate/A1 夹测，3个新进程；warm 与每调用前 idle20ms 分开。输出 allocation pool 已预热；state reset 不在时钟内。原始 phase clocks 和输出检查已保留。

| 窗口 | 每核 prepared KiB | 窗口 tokens | warm core ms | A1→窗口配对比值 GM | 进程范围 | A/A最大 |
|---|---:|---:|---:|---:|---|---:|
| A1 | 30.5 | 32 | 3.973 | 0.961× | 0.888–1.006× | 7.4% |
| W1 | 30.5 | 32 | 3.959 | 1.011× | 0.994–1.037× | 16.1% |
| W2 | 61.0 | 64 | 3.862 | 1.037× | 1.022–1.057× | 6.5% |
| W4 | 122.0 | 128 | 3.797 | 1.044× | 1.025–1.078× | 8.8% |
| W8 | 244.0 | 256 | 3.888 | 1.065× | 1.026–1.124× | 17.9% |
| W16 | 488.0 | 512 | 3.852 | 1.053× | 0.998–1.089× | 13.7% |

W4/W8 对应128/256tokens、122/244KiB 的 prepared buffer，是值得继续验证的候选；W16 为512tokens/488KiB，仍能放进 L2，不能简单宣称越过 L2 容量。窗口之间的收益差与噪声接近，无法确认最优 W 或证明已达计算峰值。warm 中 A1 自比较也偏离1，idle20 有更大离群值，完整保留在 summary.json，均不能作为通过5% A/A门槛的收益认证。

| 独立观察器：CPU sum /4096 tokens | A1 | W4 | W8 | W16 |
|---|---:|---:|---:|---:|
| prep_cpu_sum_ms | 113.479 | 104.387 | 106.802 | 107.151 |
| consume_cpu_sum_ms | 95.109 | 82.890 | 83.790 | 83.025 |

观察器独立运行，短阶段 CPU 时钟有扰动；列中的独立中位数不是可加的 wall-time 分解。W 改变阶段交替和缓存状态，本次没有 PMU 证据区分缓存、AMX/AVX 切换与频率因素。

## 用调度暴露独立计算，避免靠增大 C/R 硬凑

两行三角求解小测：同时维护 i 与 i+1 两行的累加器，先处理共同的 j<i 前缀，写回 delta_i，再完成 i+1 的 j=i 项。每行仍按原有 j 顺序做 FMA。R64 可暴露8条累加链，state 和 chunk 尺寸都不变。

C32/R64 的 solve1→solve2：1.208×，进程范围1.202–1.211×；22.38→18.54 ns/token。所有 C/R 组合两版本 bitwise 相同。仅独立 primitive 探针，尚未集成消费或测完整 KDA，因此不能换算为最终收益。

不能直接将连续两个 chunk 的 outgoing 合成更长 K：下一 chunk 的 delta 依赖上一 chunk 更新后的 state，BF16 state 量化点也会影响数值。跨步使用不同 tile/loop blocking 或两行 solve 是更自然的研究方向。

## 验证与复现

本轮验证：GEMM 135 组与 BF16 operands 的 FP32 matmul 对比；solve 45 组两行/一行 bitwise 对比并独立 reference 校验；窗口 72 组 output/state bitwise 对比。三个进程稳态 scratch 新增长均为0。

执行时持有 reports/servegen_evaluation/.pipeline.lock，暂停 amx-explore，完成后已恢复；没有调整宿主 CPU 或内核参数。Docker CPU affinity 没有预留宿主核心。

所有脚本在 research/kda_system/consumption_size_study_20261202。Docker 容器 amx-a3b-bench；命令前缀：

```sh
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench python research/kda_system/consumption_size_study_20261202/build_probe.py
# 持有共享锁、暂停其它研究容器后，分别运行 --seed 21/22/23：
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench python research/kda_system/consumption_size_study_20261202/bench_probe.py --seed 21
sudo -n docker exec -e LD_PRELOAD= -u 1458538:495 -w /workspace amx-a3b-bench python research/kda_system/consumption_size_study_20261202/bench_windows.py --seed 21
```

完整源文件/二进制/trace SHA256、image ID、CPU/cache/cgroup 信息、每次原始样本、A/A、独立 observer 时钟、跨进程范围见 summary.json 和 *_seed*.json。remote project 没有.git，source commit 为N/A，使用冻结 source SHA256。
