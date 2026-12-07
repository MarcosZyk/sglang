# Head 内多核方案：理论与实测对照

> 本文引用修正前源码及原诊断数据。后续已修复临时缓冲生命周期，更新收益见[2026-12-02 报告](../../intra_head_allocation_fix_20261202/evidence/REPORT_CN.md)。

评审日期：2026-12-02。结论：方案的数学拆分和双缓冲时序是成立的；收益预期采用的无损缩放、缓存局部性和负载均衡假设过于乐观。当前证据支持 value-only 的约 1.2× 核内提升，但共享 preparation 相对 value-only 尚未通过真实 serving 的增量收益验收。

评审对象是 CPU 分支提交 `f15adb8d7e` 的原始 B/C 方案，及其在 graph 分支的实现。当前工作区方案顶部已有后验警告，下面将它与原始假设区别对待。原文未修改。本次复用上一轮 Docker 诊断数据，额外在 Docker 读取硬件拓扑，没有重复模型基准测试。

## 1. 原方案哪些判断成立

[方案文档](../../../../sglang/research/kda_system/cache_tuning_20261111/INTRA_HEAD_PARALLEL_PROPOSAL_CN.md) 的第 2 节正确区分了：

- preparation 仅依赖当前 chunk 的 Q/K/g/β，能够跨 chunk 并行。
- value/state 可沿 value 行独立切分；每份 state 仍须按时间 chunk 顺序递推。
- 两核共享 preparation 能消除重复调用；局部 barrier 与双缓冲能够保证共享数据发布和槽位复用安全。

[实现](../../../../sglang/research/kda_system/cooperative_head_20261130/cooperative_head.inc) 已基本落实设计：207 行只进入一个 OpenMP parallel 区；231 行构造每 worker scratch；244–254 行是复制准备；256–278 行是共享窗口、局部 barrier 和 head 结束同步。窗口循环没有反复 fork/join。共享路径每 worker 每次 4K 的 prepare 调用数为 64，复制路径为 128；consume 均为 128。上一轮新增的 132 次输出/state 逐位比对全部通过。

因此收益偏小主要是成本假设问题，现有证据没有指向遗漏共享准备、错误派发或双缓冲时序错误。

## 2. Step 0 的公式是有条件的上界，不能预测真实收益

原文 144–150 行：
```text
f_out = (T_wall - T_owner_max) / T_wall
f1    = prep_time / T_wall
alpha = prep_time_A_64cores / prep_time_O_32cores
Speedup_upper = 1 / [f_out + (1-f_out)*alpha/2]
```

称为“无损上界”是合理的条件表述，并非一个算术错误。但它同时假设：

1. 准备和消费都能按同一个 alpha/2 缩放；
2. 共享数据的生产、发布、读取与复用没有额外代价；
3. 两个 rank 的阶段耗时均衡，窗口依赖没有额外关键路径损失；
4. 算子外部耗时不变。

alpha 的测法只得到 preparation 的耗时比，不能单独证明“全核降频”。该比值还混入缓存、数据布局、核间干扰、指令与调度影响；用它缩放 AMX consumption 没有直接依据。原文收集 f1，却只在“所有局部阶段同样缩放”的条件下让它从公式中消失。要预测实际收益，必须恢复阶段权重与各自的效率系数。

一个更合适的平衡阶段近似是：
```text
O: T0 = E0 + P0 + C0
A: TA ≈ EA + aA*P0      + bA*C0/pv
T: TT ≈ ET + aT*P0/pv   + bT*C0/pv + I
```

P0/C0 是同一输入下单 owner 的准备/消费时间；a、b 是各自的服务成本变化，包含面板形状、共享布局等因素；I 是窗口依赖和 rank 不均带来的关键路径修正，不是所有线程自旋 CPU 时间的总和。

令 f1=P0/T0、f_out=E0/T0、deltaE=(ET-E0)/T0，则：
```text
ST ≈ 1 / [f_out + deltaE
          + aT*f1/pv
          + bT*(1-f_out-f1)/pv
          + I/T0]
```

原公式对应 pv=2、aT=bT=alpha、deltaE=I=0 的特殊情形。该近似还不能覆盖窗口级不均，不能直接拿独立阶段中位数拟合。

## 3. Value-only：消费并没有减半

[同代码独立 core 诊断](DIAGNOSIS_CN.md) 中：

| 最长 loop worker 的阶段中位 | O1：单核/head | A1：双核/head |
|---|---:|---:|
| preparation | 1.760 ms | 1.873 ms |
| consumption | 2.620 ms | 1.722 ms |

原局部路径约 40.2% 是 preparation，A 每核仍完整执行。即使消费理想减半，局部上限也只有约 1.427×；实际消费缩短约 1.522×，因此总收益约 1.2× 符合阶段成本。

RV128→RV64 后，每个 head 的 GEMM 调用数翻倍，单核 value FLOPs 减半不等于打包、调用与三角求解耗时减半。RV64 仍是 AMX tile 维度的整数倍；“tile 未填满”不能直接作为已验证原因。窄面板缩放不足有阶段计时支持，固定调用成本与频率各占多少尚未分开。

## 4. Shared-prep：次数减半没有变成时间减半

为区别窗口批处理和共享准备，上轮加入了私有 W8 对照：

- A1：每核复制准备，W1 准备后立即消费。
- A8：每核复制准备全部 W8，再消费私有窗口，没有局部 barrier。
- T8：每核准备 4 个 chunk，共享 W8，barrier 后消费自己 RV64 的全部 8 个 chunk。

同一真实 A3B layer1 serving，B1/H32/D128、64 物理核、8192 输入/32 输出，选定层实际是两次 4K EXTEND：

| 路径 | prefill-kernel | 与 A1 配对的加速比 |
|---|---:|---:|
| A1 | 10.873 ms | 1.000× |
| A8 | 9.884 ms | 1.100× |
| T8 | 10.548 ms | 1.031× |

T8 相对 A8 的配对加速比为 0.937×，约慢 6.7%。两次独立模型加载的配对分别为 0.933×、0.941×。本轮 kernel 最大 A/A 为 6.6%，超过项目 5% 门槛，数字用于诊断，不能认证为稳定正式收益。

**分配审计补充：** 三路仍有每次调用级 worker scratch 分配、初始化与析构。A1 的准备缓冲整块零初始化，A8 不做整块零初始化，故 A1→A8 不完全隔离批处理效果。worker 阶段数字没有计入 scratch 构造/析构的直接耗时，正式 wall 则包含；目前未量化其占比。见 [分配审计](ALLOCATION_AUDIT_CN.md)。

真实 serving 的 64-worker 累计 CPU 阶段中位：

| 单次 4K | A8 | T8 | 变化 |
|---|---:|---:|---:|
| preparation | 153.934 ms | 108.524 ms | -29.5% |
| consumption | 110.119 ms | 144.403 ms | +31.1% |
| wait | 0 | 14.250 ms | 新增等待 |

准备调用数减半，累计时间只降至约 70.5%，即每次准备的平均服务成本约为 1.41 倍。减少约 45.4 ms 准备 CPU 时间，伴随约 34.3 ms 消费 CPU 时间增加与 14.2 ms 等待，处于相同量级。这些是独立阶段中位数与全部 worker 的 CPU 时间之和，不能相加作为精确 wall-time 因果分解。逐 chunk 插桩也有扰动，准备计时次数不同，故只用于定位。

A8/T8 使用同样的消费微内核和 value/state 切分，但缓冲布局、分配方式也不同；这个对照隔离整个私有/共享方案，不能单独断言某一级 cache miss 是唯一原因。

## 5. “放得进缓存”与“每窗口一个 barrier”都不足以保证快

原文 36、58、73 行用私有 state 与共享缓冲的容量推导局部性。W8 单个活跃窗口 244 KiB，双缓冲 488 KiB/head，32 teams 总缓冲 15.25 MiB，确实放得进 LLC。容量并不能保证消费核以生产核的 L1/L2 成本访问；共享发布、cache ownership 和窗口复用仍可能增加服务时间。私有 A8 也扩大了窗口，却比 A1 快，因此“窗口变大必然损伤缓存”同样不是充分解释。

原文 72–95 行的双缓冲是安全复用机制。同一 rank 执行 prepare→barrier→consume；较快 rank 可以在搭档消费上一窗口时准备下一窗口，但仍在下一个 barrier 等搭档。它没有形成独立的专职 producer/consumer 流水线。

窗口关键路径可近似写成：
```text
B0 = max_r(start_r + P[0,r]) + handover[0]
Bj = B(j-1) + max_r(C[j-1,r] + P[j,r]) + handover[j]
F  = B_last + max_r(C[last,r]) + end_handover
```
P/C 是该 rank 在对应窗口的阶段服务时间，B 是窗口 barrier 的释放时刻；算子还受最晚完成的 team 约束。若各 rank 释放时间不同，应进一步记录各自绝对时间戳。

[同步控制](../../../../sglang/research/kda_system/head_graph_ablation_20261201/sync_diagnosis_20261201/SYNC_DIAGNOSIS_CN.md) 测得同款空 barrier 的 17 次交接仅 2.35–3.13 µs，真实 T8 最长 loop worker 的累计 wait 却约 0.772 ms/4K。主要差别是等待搭档完成实际工作。W8→W16 虽把窗口 barrier 数近乎减半，serving 配对 GM 仍为 0.979×，没有稳定改善。

原报告“所有 worker 等待占比约 3%”不能替代最慢 team 的关键路径等待。现有 profile 在各 worker 分配 scratch 后分别开始计时，并选择最长 loop；它不是共同时间原点下严格最晚完成的线程。要检验上面的依赖模型，需要每 rank 的统一起点和逐窗口 prepare/consume/barrier 绝对时间戳。

## 6. 跨 socket / 不同 L3 的前提在这台机器上不成立

原文 100–108 行把 `cpu/40` 分组视作不同物理域/Socket，并声称交错组队将迫使共享数据走 UPI、严重退化。这是硬件拓扑假设错误。

本次通过 SSH 在 `amx-a3b-bench` Docker 内读取 sysfs：

| 字段 | CPU8 | CPU48 | CPU88 |
|---|---|---|---|
| physical_package_id | 0 | 0 | 0 |
| die_id | 0 | 0 | 0 |
| cache/index3/id | 0 | 0 | 0 |
| cache/index3/size | 516096K | 516096K | 516096K |
| cache/index3/shared_cpu_list | 0-239 | 0-239 | 0-239 |

系统报告这些 CPU 属于同一个 socket、同一个 die ID 和同一个 LLC。`cpu/40` 只是源码的人为分组，不能当作跨 socket 或不同 L3 ID 的证据。sysfs 不证明所有核间物理访问延迟完全相同，但足以否定文档对这些 CPU 范围的 Socket/L3 判定。

[既有配对控制](../../../../sglang/research/kda_system/cooperative_head_20261130/REPORT_CN.md) 也没有发现跨组严重退化：cross/same 时间比约 0.977，partner/same 约 0.973。受噪声限制，不能反向声称跨组更好。

复核命令（在 Docker 的 bash 内）：
```sh
grep -H . /sys/devices/system/cpu/cpu{8,48,88}/topology/{physical_package_id,die_id} /sys/devices/system/cpu/cpu{8,48,88}/cache/index3/{id,size,shared_cpu_list}
```

## 7. 理论、旧实验与 serving 必须统一边界和基线

原方案 Step 2 指定 captured A3B layer0 数据，旧实验反复调用独立 recurrent core；真实 serving 则在其他算子之间执行 layer1 的两次 4K EXTEND。旧长输入还通过重复 4K trace 构造，不能当作同一次真实完整请求。

旧 core 报告中：

- O→T8 约 1.474×，基线是单 owner；
- A1→T8 约 1.17×，才是共享方案相对 value-only 的直接增量；
- 同代码单 owner 相对冻结 baseline 还有约 5% 微实现差异，1.474× 也不全来自并行。

最新 serving 的 A1→T8 约 1.031×。它应与旧 A1→T8 的约 1.17× 对照，不能直接和 O→T8 的 1.474× 比较。旧报告也明确标记为独立 core 探索结果，并报告了超过 5% 的 A/A；不能据此认定 serving 应有确定的 1.4×。

原文引用的历史 7–8 ms 外部固定开销来自早期完整算子测量，不能原样代入当前 activation-pool/library 路径。每个比较都应在相同输入、实现、执行节奏和边界重新测 E/P/C。

当前已确认的差距是：准备和消费没有无损缩放、窗口按较慢搭档推进、原硬件分组假设错误，以及热 core 与真实 serving 的边界不同。具体缓存层级、ownership 流量或频率各贡献多少仍未量化；Docker 的 perf_event_open 返回 EPERM，现有 CPU/wall 时钟不能完成 PMU 归因。
