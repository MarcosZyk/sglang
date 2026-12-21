# Prefill G→N、N→A 直接收益

2026-12-21，固定64个物理核、B=1、L=4096、H=32、D=128，使用真实模型首个KDA层捕获。所有编译、功能验证和性能采样均在 AMX Docker 中执行。最终测量源码提交 `583f12ae7bfb03667e6003a45995bb5aeece292c`，独立分支 `research/amx-kda-prefill-module-ablation-20261221`。

## 直接结果与判断

**G→N：1.314×，延迟降低23.87%；N→A：1.706×，再降低41.39%。** 两步各自三个实际配对全部为正。因此，在这一个真实负载上，先建立CPU的head内串行执行是有效优化，架构优化能够在此基础上贡献进一步收益。

| 直接对照 | 基线→候选 latency/ms | 配对加速比 | 延迟降低 | 三组配对加速比范围 |
|---|---:|---:|---:|---:|
| G→N | 10.835→8.249 | **1.314×** | **23.87%** | 1.290–1.316× |
| N→A | 8.559→5.017 | **1.706×** | **41.39%** | 1.687–1.735× |
| G→A | 10.989→5.025 | **2.187×** | **54.27%** | 2.153–2.244× |

速度比为每条边三组直接配对比值的中位数；latency取该中位比值所属的同一实际配对，见 `representative_pairs.csv`。每组baseline为前后两次调用的平均值。不同表行来自独立对照，N/A的latency会不同。另保留各latency自身的中位数 `summary.csv`；这两列不一定属于同一pair。G→A是直接测量，不能把G→N和N→A相乘作为总收益。

## 节点定义及代码对应

| 节点 | 实际实现 | 本节点已包含的设计 |
|---|---|---|
| G | `native/gpu_baseline.cpp`，canonical GPU-flow V7，C64 | 在CPU/AMX上执行GPU式分阶段算法；保留inverse、U/Z recompute、state snapshots、独立output阶段 |
| N | `native/prefill_ablation.inc`，C64/W1/flags0 | 一个worker独占一个完整head，时间轴串行，直接残差三角求解并及时写output/update state；正常SIMD参考helper、四次BRGEMM、常规分阶段operand处理、持久workspace |
| A | 同一executor，C32/W8/flags3 | 寄存器循环组织；producer/转换/布局融合和incoming两次→一次，总消费四次→三次BRGEMM；C/W粒度与阶段排序联合优化 |

N/A共享 `native/prefill_core.inc`，生产private实现也复用同一核心。N已经使用AMX和正常AVX512向量循环，保留公共buffer复用等基本工程处理；没有用标量实现、额外复制、反复分配或强制屏障压低N。N/A每chunk均只生成一份state的B operand，A优化其转换/转置/打包方式。

**G→N应解释为“head内串行算法及数据流改造”的完整包。** 串行依赖使直接求解和即时state/output处理成立，解除GPU并行流程需要的额外计算和全序列中间存储。此次整体收益支持这个设计点，但没有单独量出inverse移除、阶段合并或state I/O各自的贡献，不能把23.87%归给某一个操作。

**N→A仍然是单核head执行优化。** 其三个模块与[上一轮内部消融](../prefill_module_ablation_20261221/REPORT_CN.md)对应。本轮直接测完整包；上一轮的局部百分比只能说明模块贡献，不能与本轮绝对延迟拼成同一次测量。没有引入value多核或共享preparation，V仍属于后续独立节点。

W8在当前代码中先准备一个窗口，再依次消费其中各chunk。它改变中间buffer和阶段访问顺序；没有将八个chunk合为一个GEMM，也没有减少算法必需的每chunk state更新次数。此轮C32/W8是联合优化，不能把N→A写成W8或state I/O的单项收益。

## 计时与输入协议

新增G的 `kda_paper_gpu_v7.run_out` 仅提供caller-owned output和C++ body时钟，调用原来的 `check/Work.size/prefill`，保留safe-gate/large-grid策略及数学路径。原canonical入口仍保留。N/A使用同类型的 `kda_prefill_ablation.run_out` 时钟。

三者均计入参数验证、共同output清零、完整recurrence、正常OpenMP派发和结束同步；排除Python/torch.ops/C10、上游conv/gate/norm、输入准备及state reset。G原有库阶段scratch构造仍在计时内，未另外添加工作。主数据不是phase时钟相加，也不是layer/model latency。

G消费上游已累加的chunk64 FP32 gate prefix，N/A消费activated gate。沿用现有prefill recurrence边界，prefix在所有主计时外准备；**G→N尚未计入省去上游prefix计算的收益**。

最终协议一次生成captured QKV、activated gate、beta和prefix；使用持久输入/output/state buffer。每次主调用前把相同数据覆盖回固定输入buffer，并重置相同state。入口刷新在kernel时钟之外，没有逐臂新建大块tensor/storage。N/A也统一刷新prefix，尽管不消费它。该协议用于本次直接比较，未改变默认prefill实验标准，也未套用decode的cold_all。

复用上一轮捕获，不新加载模型。捕获位于AMX项目 `research/kda_system/inputs/fixtures/prefill_module_l4096.pt`，大小239,891,004 bytes，SHA256：
`e9a54063e86eae08e5ac2650ca08d59c5776f5ffb16c5414ab314fcf1111e8ec`。
模型revision与原捕获来源见上一轮 `capture_manifest.json`。

## 入口差异诊断记录

最终数值来自预先修正入口刷新方式后的run2，未选择三轮中最快的结果。前两轮全量保留为诊断：

| 回放条件 | G→N | N→A | G→A | 用途 |
|---|---:|---:|---:|---|
| run0：普通warm回放 | 1.293× | 1.784× | 2.115× | `diagnostic_warm/` |
| run1：逐臂重建conv/gate/prefix tensor | 1.221× | 1.525× | 2.143× | `diagnostic_rebuild/` |
| run2：持久buffer、逐臂覆盖相同输入 | **1.314×** | **1.706×** | **2.187×** | 本报告主结果 |

run0中A在N→A/G→A两种对照里的延迟中位数为4.682/5.252ms，相差约12.2%，据此检查输入入口状态。run1的大块重复分配不是合适的刷新方式，其A/A波动反而增大，故改为固定buffer。run2中A两个对照的中位数为4.938/5.008ms，相差约1.4%；G两个对照相差约0.6%，N相差约1.3%。

这说明统一入口后本轮的比较一致性改善；未测量cache/frequency等硬件计数器，不能据此锁定run0差异的微观原因。不同协议下两步方向始终一致，但最终数字的适用条件是本报告声明的入口协议。

## 验证与使用范围

- 最终一个回放进程，每条边3组A/C/A、每臂一次调用，27个主样本与9个pair全部保留；没有删点、自动扩测或A/A门禁。三条边A/A最大差异分别为3.43%、1.91%、5.08%，仅报告波动。
- G新入口与原canonical入口的output/state逐位一致。N/G output与state NRMS分别为0.002883/0.000790，A/G为0.002994/0.000792，均finite且低于采样前声明的0.02；A与production private pv1逐位一致。
- 27次主调用均核对output/state与本版本功能参考逐位一致；native/G persistent workspace增长和G initialized bytes增长均为0。
- 64个worker预创建并逐核绑定到物理48–79、88–119，后两组各32核，预留全部SMT兄弟。N/A实际32个head owner，两组各16个；所有版本的正常线程预算和同步计入时钟。G保留原staged任务划分，`binding_after_G_via_N_audit`只是G warm call后的公共team绑定检查，不能作为G活跃任务数。
- 隔离会话存活检查通过；wrapper退出0，恢复记录complete=true、errors=[]、affinity_mismatches=[]，helper已移除。原始记录包含不可迁移kernel线程和部分IRQ限制；不宣称操作系统完全无扰动。
- 最终源码、二进制哈希、27样本/9pair、配对算式、绑定和恢复在Docker内复核通过，见 `verification.json`。

这是单一真实层输入、固定P64/B1/L4096的设计决策证据，足以判断G→N有效、N→A有额外净收益。三组配对不用于宣称统计显著性或所有长度都获得相同收益；此轮没有新增V、layer/model或完整论文矩阵。

## 保存与复现

主结果位于当前目录；前两轮只放在 `diagnostic_warm/`、`diagnostic_rebuild/`。每轮 `raw_context.tar.gz` 压缩保留完整隔离snapshot/ready/audits/events/restored和helper日志，避免散放大体积开发产物。大型输入和.so按现有规则留在AMX，哈希见provenance；代码由Git提交恢复，不保存源码副本。

在AMX主机以现有Docker wrapper运行，输出路径必须尚不存在：

```bash
bash research/kda_system/bench/run_isolated.sh \
  research/kda_system/results/prefill_flow_ablation_20261221/config.json \
  research/kda_system/build/runs/prefill_flow_reproduce \
  64 600 prefill_ablation interleaved
```

实现提交：N/A共用核心 `fc4cd52a85`，G时钟及直接对照 `4fee9a272a`，最终持久输入刷新 `583f12ae7b`。中途逐臂重建输入的提交 `4e22966d8f` 已被最终实现替换，不留第二份可执行runner。最终主数据与前两轮诊断均保留原始来源，不与旧论文时钟混拼。
