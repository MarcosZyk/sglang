# Prefill N→A 三模块内部消融结果

2026-12-21。实现提交 `fc4cd52a85ae309b15f8dc5d8d76702b61639586`，独立分支 `research/amx-kda-prefill-module-ablation-20261221`。所有编译、功能检查和性能采样均在 AMX Docker 中执行；默认 serving 标签和 decode 未改变。

## 结论

固定 P64/B1/L4096/H32/D128，完整 N→A 的直接配对收益为 **1.752×**，kernel latency 从 **8.269 ms 降至 4.719 ms**，降低 **42.93%**。三个模块在逐步加入时均有明确正收益；从完整 A 中关闭模块，也支持其作用。三组直接配对中，逐步增量的速度比范围分别为 1.231–1.292、1.228–1.258、1.134–1.147；全部原始样本保留。

这轮足以支持按“寄存器循环组织、Vector→AMX operand/GEMM 协同、C/W 粒度与阶段排序”解释单核优化包。完整 A 上 operand/GEMM 模块的净作用最大；C32 会削弱寄存器模块的边际收益，同时放大每 chunk 的 operand/阶段切换成本，表现出可解释的协同。

## 实现与计时边界

N=C64/W1/flags0，使用 AMX、直接残差三角求解、即时 output/state update、持久 workspace。系数自然共享 decay/weighted key；普通 SIMD dot 与行更新 solve 保持优化版的 FMA/归约顺序。普通 FP32 materialization、转换和 BF16 交错打包分阶段执行。安装的 stock pack 拒绝 full-N=128 布局，最终用正常可向量化的 BF16 双行交错循环适配，不增加面板复制或强制内存屏障。

R=C64/W1/flags1：联合系数扫描与活跃行寄存器 solve。
RP=C64/W1/flags3：再加入直接 producer、融合转换/布局处理以及 incoming 两次→一次；总消费为四次→三次 BRGEMM。
A=C32/W8/flags3：再调整 C/W。所有版本每个 head 仍由一个 worker 独占完整 state，chunk 沿时间串行。

主计时为一次完整 `kda_prefill_ablation.run_out` 的 C++ body：包含共同输出清零、prepare/consume、正常 OpenMP 派发与结束同步；排除上游 conv/gate/norm、Python/C10 和计时前 state reset。输出 buffer 由调用者持久持有。不是逐 phase 时钟之和，也不是 layer/model 时钟。

一次干净模型加载，通过现行 S2 的两次 warm-only 请求捕获真实首个 KDA 层输入；服务退出并清理 IPC 后，在一个独立回放进程中测六条直接边，各三组 A/C/A、每臂一次调用，共54个主样本。捕获请求的 warmup 性能未用于收益结论。Prefill 沿用正常缓存口径，未套用 decode 的 cold_all。

## 逐步加入三个模块

| 直接对照 | 增量设计 | 基线→候选 latency/ms | 配对加速比 | 延迟降低 |
|---|---|---:|---:|---:|
| N→R | 寄存器循环组织 | 8.028→6.364 | 1.262× | 20.73% |
| R→RP | operand/GEMM 协同 | 6.363→5.122 | 1.242× | 19.51% |
| RP→A | C64/W1→C32/W8 | 5.112→4.502 | 1.136× | 11.93% |
| N→A | 完整单核优化包，直接测量 | 8.269→4.719 | 1.752× | 42.93% |

每条边的加速比为三组直接配对比值的中位数；latency 列取该中位比值所属的同一实际配对，见 `representative_pairs.csv`。没有把各版本非配对中位数相除，也没有选择最快样本。另保留各 latency 自身中位数的 `summary.csv`，其中 latency 两列不一定来自同一 pair。

逐步增量依赖加入顺序，不能把20.73%、19.51%、11.93%相加，也不能将三个局部速度比相乘作为总收益；总收益来自独立的 N→A 直接对照。

## 完整 A 上的关闭对照

| 直接对照 | 唯一恢复的模块 | 基线→A latency/ms | 配对加速比 | 延迟降低 |
|---|---|---:|---:|---:|
| A_no_R→A | 寄存器循环组织 | 5.254→4.679 | 1.123× | 10.95% |
| A_no_P→A | operand/GEMM 协同 | 6.457→4.666 | 1.384× | 27.74% |
| A_no_CW=RP→A | C/W 调度 | 5.112→4.502 | 1.136× | 11.93% |

各对照共用 executor、完整 head、正常线程预算、输出初始化和持久 workspace。关闭 R/P 时 C32/W8 保持不变；关闭 CW 时保留 R/P，恢复 C64/W1。没有混入 head 内多核、共享 preparation 或公共工程修复。

## 为什么两种 ablation 的贡献不同

**寄存器模块在 C32 上收益变小。** 系数和前代求解的每 chunk 工作为二次项，按全序列计近似随 L×C 增长。C64→C32 后，这部分工作减少，所以 R 的边际收益从 N 上的20.73%变成完整 A 上的10.95%。同一模块在不同工作量下的相对作用不同，两个数字不矛盾。

**operand/GEMM 模块在 C32 上更重要。** chunk 数从64变为128，state packing、布局/转换和 GEMM 阶段切换发生得更频繁；producer 合并遍历和减少一次 incoming 调用的价值被放大。其净作用从 C64 的19.51%提高到 C32 的27.74%。N/A 都只打包一次 state，收益不是通过让 N 重复 state packing 制造的。

**C/W 模块是 preparation 节省与 consume 增负之间的权衡。** 独立诊断入口测得活跃 worker 的 preparation 中位时间由 RP 的2.473 ms降至 A 的1.474 ms，consume 由2.040 ms升至2.271 ms。减小 C 明显降低块内系数工作，但更频繁的 state 维护和小形状调用使消费更贵；完整 C++ 配对仍获得11.93%净收益。

下表只用于解释方向，来自单独的 `audit_out`，含窗口 phase clock 开销；不能相加替代主 wall-time，也不能从它与主时钟的差额反推 dispatch 成本。

| 配置 | 活跃 worker preparation 中位/ms | 活跃 worker consume 中位/ms |
|---|---:|---:|
| N | 4.306 | 3.434 |
| R | 3.011 | 2.823 |
| RP | 2.473 | 2.040 |
| A | 1.474 | 2.271 |
| A_no_R | 1.931 | 2.572 |
| A_no_P | 2.103 | 3.633 |

这轮 CW 是联合改变，未分离 C32 与 W8 的单项收益。因此不能将11.93%写成“W8的收益”或“state I/O减少11.93%”；W8没有将八个 chunk 合为一个 GEMM，也没有减少每 chunk 必需的 state 更新次数。

## 正确性、隔离和有效性

- 固定64个预创建、逐核绑定的 worker，后两物理组各32核；保留全部 SMT 兄弟。实际32个 head owner，每个物理组16个。空闲32个 worker 的正常 region 开销计入所有版本，不宣称单 head 方案用满64个计算核。
- 部分 chunk、跨 chunk 边界、非连续 QKV、不等长请求、空序列、无效 slot、非零 state 与默认 private pv2/pv4 验证通过。相同 C 的输出和完整 state 逐位一致；冻结 fixture 的 state/conv 逐位一致。
- 真实 L4096 的 A/N 跨 C 输出 NRMS=0.002035，state NRMS=0.000373，均低于采样前声明的0.02；全部 finite。
- 54次主调用 workspace growth=0。C64 scratch 经功能检查保留 W8 高水位容量，主 N/R/RP 实际仅消费 W1；A/RP 等也保留已初始化的 reference scratch。不能用 capacity 代替实际活跃缓存工作集。
- A/A最大差异6.83%，全部样本保留，无自动重跑、删点或门禁筛选。每条逐步增量的三个 pair 均为正。本轮仅三组配对，不报告统计显著性。
- 服务退出、IPC清理和隔离恢复均通过；恢复记录无错误、无 affinity mismatch。本轮隔离控制器容器已移除，benchmark 与其他容器恢复原 CPU 范围和状态。

## 论文呈现建议与限制

主 ablation 保持 G→N→A→V，N→A 用完整包的直接收益。第二步按三个模块展开设计叙述；若展示内部图，使用逐步增量表，并以关闭对照说明模块交互。完整 A 上 operand/GEMM 协同应获得较多解释篇幅，寄存器组织与 C/W 调度都有约11%的净作用，适合作为共同组成部分。

此轮只覆盖一个真实模型层输入、P64/B1/L4096、recurrence kernel；不是正式多长度论文矩阵，不提供 G/V 或 layer/model 新收益。后续主实验按最终确认的节点和负载直接配对，不能把本轮数值与旧时钟相拼接。

## 保存与复现

实现见 `native/prefill_core.inc`、`native/prefill_ablation.inc` 和 `bench/diagnose_prefill.py`。全部主样本在 `samples.jsonl`、配对在 `pairs.json`；功能记录、worker audit、源码/二进制标识和恢复验收均已保存。`raw_context.tar.gz` 保留一次模型捕获和隔离的必要原始上下文，成员校验见 manifest。

239,891,004-byte捕获文件在 AMX 的 `inputs/fixtures/prefill_module_l4096.pt`，Git 按既有规则忽略大型 .pt；SHA256和原路径链接见 `capture_manifest.json`。一次失败功能检查生成的 core dump已清理。没有新增开发版本副本或第二份默认生产 kernel。
