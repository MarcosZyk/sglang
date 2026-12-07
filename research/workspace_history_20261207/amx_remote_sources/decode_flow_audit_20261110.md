# KDA batched decode：实际执行审计与最小设计验证

日期：2026-11-10。本轮是源码与已有证据审计，没有启动 benchmark、没有编译、没有改变服务或现有实现。最近完整公平实验为 `reports/kda_system/servegen_minimal_v2_20261110/`；后续新候选必须在共享通用修复之后比较。

## 1. 当前实际比较没有 decode 算术设计差异

ServeGen minimal v2 的 `plan.json` 将唯一测量差异固定为 `kda_system.forward(C32,mode7)` 与 `kda_optimality.forward(C32,mode7,tune7)`。

- 调用位置：该目录 `plugin/kda_runtime.py:91–94`。
- 两边 length <=16 都选择 `selected=2`。`kda_system.cpp:129–144` 与 `kda_optimality.cpp:246–261` 的短递推具有同一计算结构。
- tune7 的 blocked state/delta packing 与 paired weighted-key scan 作用于长路径；普通单 token decode 不执行它们。
- `kda_next.cpp` 是隔离的后续库，不是该完整模型 campaign 的 serving core。其 tune bit8 可采用短路径 focused scratch，但该候选不能冒充当前已集成结果。

因此，最新 decode core GM 0.984706 并不构成新 decode 算法设计失败的证据；当前两条 decode 路径本来没有设计差异。它仍是必须保留的实际配对耗时结果，不能从源码相同推断噪声已经解释完毕。

## 2. 当前 decode core 做了什么

每个独立 task 对应 `(sequence, head)`，从 FP32 canonical state `[slot,H,V,K]` 的一个 128×128 head 开始。其调用顺序为：

1. Python bridge 激活 raw log-gate、beta，转换 metadata。
2. C++ 进行 shape/state-slot 检查并分配清零 BF16 输出。
3. `at::parallel_for(0,N*H)` 分派 head tasks；每个 callback 创建完整 C32 Scratch。
4. 对每个 token，完成 Q/K BF16→FP32、L2 norm、log-gate exp。
5. 对每个 value row，将 128 个 FP32 state 元素放入 8 个 ZMM，在寄存器中完成 decay、key prediction、delta write、query readout，再写回 state 与 BF16 output。
6. 返回 output，模型后续执行 gated RMSNorm 与输出 projection。

短路径并没有以下长序列工作：完整 state 转置、AMX operand packing、三角 inverse、chunk coefficient matrix、Delta 矩阵、状态 snapshot。

`selected=2` 已保持 state row 在寄存器中完成读–改–写；删一个虚构的全 state 临时副本或改写为 AMX GEMM不是合理优化目标。每个 request 的 state 不同，batch 增大也不会使所有 query 共享同一个 state 矩阵。

## 3. 必要工作、可消除工作与并行边界

|工作|语义需求|设计判断|
|---|---|---|
|本 token 的 Q/K normalization、alpha/beta activation|必要|每个 token/head 计算一次；存储可以复用，值不能跨 token 沿用|
|state decay/predict/delta/update/readout|必要|同一 value row 的预测误差需要其 key 维归约；不同 value rows、heads、sequences 独立|
|不同 token 对同一 state 的递推次序|必要|普通 decode 为每请求一个 token；短 append 必须维持该请求/value-row 的 token 顺序|
|C32 全量 Scratch 初始化|短路径不必要|约298KiB/callback，短路径只有 q/k/e 三行有效；应在公平两边共用 focused/可复用工作区|
|raw-gate→log-gate→alpha 的全量临时 tensors|数学值必要，物化非必要|可在 decode 入口结合 normalization 一次生成 row operands|
|每层/每步重新计算 exp(A_log)|参数不变时不必要|可按模型 layer/version 缓存不可变 factor，原始 raw gate 每步仍需更新|
|idx/cu dtype 转换与同组 metadata 的重复准备|格式必要，重复物化可消除|缓存必须按实际内容/调度版本失效，不能只按 tensor 地址判断|
|output 先清零|invalid-slot 语义下必要，正常 live 区可覆盖|优先共享修复，不能盲用 empty；已有首次触页反例必须保留|
|norm 行在每个 value-row task 中重复计算|非必要，但可能降低一次额外屏障|应对比“单阶段重复少量共享算术”与“两阶段只算一次”净耗时|

shape/state-slot 检查是执行安全前提；N=1/4/8 时其开销很小，没有证据前不应将它们列为主要瓶颈。

## 4. Batched decode 的两个不同问题

### 4.1 任务供给

当前 task 数为 `J=N*H`。H32、P64 时：B1 有32任务，B4有128，B8有256。单请求 head-only 供给不足；batch 本身已经使并行度充足。

将每个 head 拆成 R 个独立 value-row tasks 可增加任务数 `J=N*H*R`，但此项只应在 task 供给不足时启用。初始 dispatch 可用最小满足 `N*H*R >= P` 的 R，从 `{1,2,4}` 选择；R=1 是稳定基线，不依据此公式宣称最优。

当前 ServeGen 记录还显示 offered B8 实际 decode batches 为 `[1,7]`，所有三轮/执行臂一致。因此 operator 验证可以固定B8，但端到端 policy 和解释必须采用真实 active batch；不能把提交请求数当作每步 kernel batch。

### 4.2 工作集与层间缓存干扰

单层 FP32 state footprint 为

`B * H * 128 * 128 * 4 bytes`。

H32 时，B1/B4/B8 分别为2/8/16MiB；一个 head 为64KiB。本机已核查 L1D48KiB、L2 2MiB。单 head fit L2 不意味着完整模型 decode 的 state一直驻留。

A3B实际含20个KDA层，B8活跃请求的KDA状态总量约320MiB，层间还有MoE、projection及MLA访问。连续更新同一层 state 的 standalone kernel可以得到 warm-cache 上限，却可能忽略完整模型真实复用距离。最小补充应为“单层反复更新”与“20层state轮转”，保持同一 B/H/算术，区分缓存复用条件。其结果仍是状态复用距离对照，不是通过容量值直接推断某级cache-miss；当前 PMU EPERM，不能虚构 counter 证据。

## 5. 不重复 normalization 的行并行方案

TLS 能够复用内存，但不能跨 token 缓存 q/k/alpha 的值。分派给不同 worker 的 value rows 还需要看到同一 token 的 normalized operands，单独的 worker TLS 无法自动共享这些值。

最小三路对照为：

1. **Head-fused**：每 task 一个 head，一次 normalization，SIMD 完整128 value rows。
2. **Row-fused**：task 拆 R 个 value blocks，每 block 自己做 normalization。增加少量共享算术，但保持一个并行阶段。
3. **Normalize-once + row update**：phase1 每 head 生成共享只读 q/k/alpha，phase2 按 value rows 更新state；使用 call-level 可复用 buffer，phase1 完成的 barrier 保证消费顺序。

单 token、H32时额外共享 normalized buffer 是 `3*B*H*128*4`，即B1约48KiB、B8约384KiB，远小于state；但第二次 parallel dispatch 和屏障可能主导短调用。可以把该 buffer 的存储放在 scheduler caller的TLS中复用，同时保持每次 call 的 generation/lifetime，不能复用旧token值。

粗粒度时间模型可写为：

- head-fused：`ceil(J/P)*(t_norm+t_state)`；
- row-fused：`ceil(J*R/P)*(t_norm+t_state/R)`；
- normalize-once：`ceil(J/P)*t_norm + extra_dispatch/barrier + ceil(J*R/P)*t_state/R + operand_buffer_cost`。

B1/H32/P64，R2可能降低 state 关键路径；B4/B8已经有多个 head task waves，继续拆行通常只增加重复 normalization 与调度成本。公式用于形成可检验选择，不把工作量近似当成实测结果。

旧 `kda_cpu_resources.short` 和 `kda_cpu_cache_reuse.short` 仍然只有 `N*H` tasks，其 rows 参数在每个 head 内改变循环顺序，并未增加跨 worker 的 row task。此前单核 row-locality/control 的负面结果不能代替新的 B1 任务供给实验。

## 6. 一个真正改变计算依赖图的候选

现有 readout 在获得 delta之后，对更新后的 live state 做 query dot。数学上可以写为：

`prediction = R*k`

`old_readout = R*q`

`delta = beta*(v-prediction)`

`output = old_readout + delta*(k^T*q)`

`new_state = R + delta*k^T`。

其中 `k^T*q` 每个 token/head 只计算一次。可以在同一次 state row加载中并行累加 prediction 与 old_readout，再分别完成 state写回与output标量修正。这不减少必要state读写，也不必减少总FLOPs；它使readout不必串行等待rank-one更新，有机会提升独立指令并行度、缩短关键依赖。

该候选需要独立A/B。浮点求和与乘加顺序会改变，因此应先通过 BF16 output/FP32 state误差测试、长期递推测试和trained-model输出对照，不能直接假设bitwise等价。

## 7. 建议的最小新验证

先把focused scratch、通用生命周期修复公平共享，不再比较旧未修复baseline。在H32/D128、64个均匀物理核上先做：

- B1/B4/B8，T=1，head-fused / row-fused R2 / normalize-once R2；
- B1另加R4，验证32-head供给与更细粒度调度的取舍；
- 相同三组B，head-fused原DAG vs双dot/readout修正DAG；
- 一组20层state轮转，对比单层warm reuse。

短 append T<=16属于不同复用模式；可以用一组T8/B1检查新dispatch不会退化，不扩成大矩阵。

计时保留总operator wall、准备、output allocation、workspace、normalization、state算术、dispatch/barrier。各worker phase CPU时间可以累加，不能把其总和当成wall。时钟放在callback/head边界，避免逐value-row计时污染几十微秒的算子。每种candidate保留同进程A/A与交错A/B、同一state reset，完整输出/state检查。

## 8. 完整模块中另有可融合的CPU桥接

`plugin/kda_runtime.py:61–75` 在普通decode中进行raw-gate float、bias、exp factor、softplus/sigmoid、beta和int32 metadata准备；norm_row又生成alpha。在小batch上，这些多次dispatcher调用可能比共享 O(D) 算术更昂贵，应分语句profile并考虑专用raw-input recurrent入口。

`kimi_cpu_plugin/fp32_conv.py:52–71` 的decode bridge使用 state gather、cat windows、multiply/reduce、SiLU、state scatter，构造多份中间结果。`resident_bridge_v3` 主要优化B1 prefill卷积，并非新的decode卷积实现。

`sitecustomize.py:15–23` 的sigmoid RMSNorm桥由多个Torch算子组成；`resident_bridge_v3.py:36` 对小输入保留旧norm路径。这些共用兼容桥可独立优化，必须在两边保持公平。若将core输出norm融合到head task，需要清楚说明这是完整KDA module的边界，并保留原先BF16 core输出的rounding语义。

## 9. 已有测量的含义

最新完整实验decode core按请求组累积的baseline中位数：B1短/中/长输入约176.600/171.741/177.116ms；B4 equal约262.516ms；offeredB8约456.284ms；B4 ragged约251.232ms。它们包含20层、整个输出过程及实际scheduler batches，不能命名为单token/单layer latency。

这些B1 decode core总量接近，是历史输入长度不再进入KDA每token计算规模的已有支持。端到端TPOT仍会受MLA、MoE和服务调度影响。新的operator设计应通过相同实际batch和state复用距离解释效果，而不是再次扩大端到端case数量。

来源：`servegen_minimal_v2_20261110/{plan.json,analysis.json,batch_geometry.csv,plugin/kda_runtime.py}`；`research/kda_system/{kda_system.cpp,kda_optimality.cpp,kda_next.cpp,kda_cpu_resources.cpp,kda_cpu_cache_reuse.cpp,clean_workspace.cpp,CPU_ISSUE_LEDGER.md}`。
