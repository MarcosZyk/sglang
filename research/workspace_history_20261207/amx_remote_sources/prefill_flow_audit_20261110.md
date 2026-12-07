# KDA AMX prefill 执行流程审计与有限窗口并行方案

日期：2026-11-10。仅源码审计；本文件未启动 benchmark、编译或模型服务，也不将预期收益写成测量结果。

## 1. 当前实际集成路径

`kimi_cpu_plugin/kda_runtime.py:76–79` 分别调用 `kda_system.forward(...,chunk=32,mode=7)` 与 `kda_optimality.forward(...,chunk=32,mode=7,tune=7)`。模式 7 对单 sequence 追加长度 ≤16 使用 SIMD recurrence，其余使用 canonical AMX 模式 8。

当前完整模型并未调用 `kda_next.forward`。`kda_next` 已有 focused scratch、tail-only 初始化和 fused gate preparation 的隔离候选，但不能将其 standalone 效果当成当前服务的效果。最新公平比较使用相同 resident_bridge_v3、环境修复和实际请求计划；不应回到未修复 baseline。

当前 prefill 在 `kda_optimality.cpp:246–249` 的 `parallel_for(0,N*H)` 中执行。每个 task 拥有一个 sequence/head 的整个 state，沿该 sequence 的 chunks 顺序推进。`kda_system.cpp:129` 左右是相同的 whole-head 调度结构。

## 2. 真实依赖图

对 chunk c：

1. Q/K normalize、log-gate→alpha（opt:290–292）。
2. inclusive gate scan，生成 Kbar/Qbar（294–299）。
3. 当前 FP32 state→BF16 incoming operand（300–313），一次 AMX GEMM 同时计算 Kbar*S 和 Qbar*S（314）。
4. 独立于 state 的局部 F/L 构造（342–350，canonical 当前用 SIMD，复杂度 O(C²D)）。
5. SIMD forward substitution 求实际 Delta（352–356，复杂度 O(C²Dv)）。当前 complete core 没有 GPU 式提前生成所有 chunk 的 M/U/Z。
6. F*Delta readout GEMM 与输出转换（357–358）。
7. reverse gate scan 生成 packed Wend（363）、Delta 转置/转换（376）、state decay（383）、AMX outgoing（384）。
8. 下一 chunk。

normalize、inclusive/reverse scans、F/L 与 Wend 均不依赖 incoming state，能够提前计算。Incoming GEMM 依赖上一 chunk 的 state；Delta 依赖 incoming prediction 与 L。Delta 产生后，readout F*Delta 与 outgoing Delta^T*Wend 在数学上互相独立。

现有代码先 readout 后 outgoing，因此 readout 也被排在下一 chunk 的 state 路径上。可以在得到 Delta 后将 readout 交给另一任务；因为 Qbar*S 已在 incoming GEMM 中计算，只须保留 O_old、F、Delta，不须保存整块 incoming state。但该方向要独立验证额外任务/缓冲/同步是否划算。

## 3. 必要计算与实现冗余

| 内容 | 数学必要性 | 实现层结论 |
|---|---|---|
| Q/K normalization 与 gate activation | 保持当前模型语义需要 | 可提前或融合，不能随意省略；归约顺序变化须通过数值检查 |
| Kbar*S、Qbar*S | 需要读取 incoming state | 合并成 2m-row GEMM 已经有共享 state packing，是应保留的复用 |
| F/L 与 triangular solve | KDA 的 channel gate/delta 机制需要 | SIMD、AMX 子块、inverse/WY 等是实现选择；新分解须计入额外准备成本 |
| outgoing state update | 下一 chunk/decode 需要 | 可按 value rows 独立执行 |
| FP32 whole-state 转置副本 | canonical 路径不需要 | 当前 canonical 已不物化全 FP32 transpose；只直接转换成 incoming packed BF16 |
| 所有 chunk 的 state snapshots | 当前 streaming 路径不需要 | 不应照搬 GPU separate-output kernel 后强行增加 O(T/C*H*D²) 的快照 |
| `z.a` 全矩阵清零 | direct solve 只读取严格下三角，全部读位置已被写入 | canonical 可消除 upper/diagonal clear |
| `z.delta` 全矩阵清零 | live rows 在 solve 时全部覆写 | 仅 readout K=C 会读取的 short-tail rows 须为零 |
| `z.coeff` 清零 | readout 会读取因果上三角 | 上三角和相关 padding 须为零；不能整项删除 |
| `z.kend` 全矩阵清零 | tune7 的 paired_weight 不使用它 | 这一路径可消除；其他模式仍有用途 |
| `z.kb` 全清零 | blocked_delta 覆写整个 C×D，含 tail padding | tune&2 路径可删除这次清零 |
| `z.bp` D² 全清零 | outgoing 只读 C×D，而 producer 覆写有效 token pairs | 只需清零未覆写的 token-tail pairs |
| 输出 tensor 全零初始化 | 有效 slot 的全部输出最终覆写 | 语义上可改为 empty 并显式处理 invalid slots；并发首次触页可能改变耗时，需独立验证，不等于必然更快 |

这些修复若作为通用正确实现/生命周期修复，应与 baseline 共享；只有明确作为研究设计的布局/复用/调度消融才应形成对比轴。

## 4. 工作集：容量只是约束，不能替代耗时归因

本轮读取 `/sys/devices/system/cpu/cpu0/cache/index*` 得到 L1D 48KiB、L2 每核 2MiB、逻辑共享 LLC 504MiB。它们并不能揭示用户指出的三个物理域之间的真实距离，也不证明某段耗时由 cache miss 导致。

原 Scratch 大小为

`4*(D²+10CD+2C²) + 2*(D²+4CD+C²)` bytes。

D=128、C=32 时为 305,152 bytes，即 298KiB。canonical 的 s、pfx 未使用，db 未用于完整路径；tune7 的 kend 也未用于 paired scan。短 recurrence 实际只需 q/k/alpha 三行，1536 bytes。`kda_next.cpp:19` 已有分模式的 focused scratch 候选，但尚未集成当前 core。

每 head FP32 state 是 64KiB，加 canonical scratch 仍低于 L2 容量。但整个 state 大于 L1D，shared input、coefficient、pack buffers 的地址冲突、访问顺序与所有权变化仍可能影响成本。只有分阶段 timings、同算术单因素对照及可用硬件 counters 能确认具体原因。

## 5. 可实施的有限窗口两阶段方案

目标：B1/H32 使用 64 核时，将 state-dependent 阶段任务从 32 增加到 64，同时避免每个 value slice 重复 normalize/F/L。

### Phase A：chunk/head 并行准备

每个 window 取最多 W 个 chunks，只枚举实际存在的 `(sequence,head,chunk)`，不把短请求 padding 到最长请求。独立生成：

- `R_bf16[2C,D]`：Kbar/Qbar incoming rows。
- `L_fp32[C,C]`：strict lower coefficients。
- `F_bf16[C,C]`：readout coefficients，causal padding 已清零。
- `Wend_VNNI[C,D]`：outgoing right operand。
- `tail_fp32[D]`：chunk total channel decay。

V/beta 从原输入读取。Q/K/alpha 是准备 task 的临时工作空间，不保存成全序列 FP32 tensor。只保存这些下游真正消费的表示，D=128、C=32 的 prepared chunk/head 大小约为：

`6CD + 6C² + 4D = 31,232 bytes`。

F 可提前转换为 BF16，因为当前 readout AMX 路径本来会作该转换；L 保持 FP32，维持 direct substitution 的精度路径。

### Phase B：value-row 所有权与顺序递推

将 task 改为 `(sequence,head,value-slice)`，例如 Rv=64，每个任务沿 window 的 chunks 顺序推进自己的 state rows：

1. Pack `S[value_slice,K]` 为 incoming B，GEMM `(2m×D)*(D×Rv)`。
2. 对本 slice 求 `(I+L)*Delta_slice = beta*(V_slice-incoming)`。
3. Readout `(m×C)*(C×Rv)`，输出本 slice。
4. Outgoing `(Rv×C)*(C×D)`，更新本 slice state。

L/F/Wend 是只读共享数据，不重复生成。不同 value rows 没有依赖或归约，符合原 KDA 方程；每个 slice 在本 sequence 内维持 chunk 因果顺序。

新增 private workspace（不含 shared prepared）约为 `2D*Rv + 16C*Rv` bytes；加本 slice state 后约为 `6D*Rv+16C*Rv`。C32/D128/Rv64 的该 working-set 估计为 80KiB，适配 L2，但没有声称驻留 L1。

### 必须验证的代价

- 每 window 有两个 parallel_for / barrier；W 小会增加 team dispatch。先对照 W=8/32，不能预设越细越好。
- Rv=64 的 GEMM shape 与 Rv=128 不同，吞吐/packing/kernel-cache 行为可能变化。
- shared prepared 的额外写入/读取与跨物理域传递，可能抵消更高并行度。
- baseline 与候选 reduction/GEMM 路径须做 FP32-state、output、continued decode 的误差验证；不以单独 outgoing 正确代替完整 core 正确。
- window 准备应限制在有限 workspace，不能保存全序列 FP32 Q/K/alpha、M/U/Z 或 state snapshots。
- 固定 per-call value partition，以维持 state ownership；window 枚举省略已结束的 sequences。若自适应更改 partition，额外迁移须计入成本。
- 各个 worker 的 SIMD/AMX 资源理论上可并行，不意味着同步 ATen brgemm 调用自动与下一段 packing 重叠；需要 task/pipeline 或更底层实现支撑。

## 6. 最小验证顺序

不扩成全矩阵：沿已有 ServeGen 最小集验证关键四点即可。

1. B1，326 与 6843 tokens：比较长短输入、32 vs 64 有效任务供给。
2. B4 equal，1286 tokens/request：已有 NH≥P 时是否因新阶段边界而回退。
3. B4 ragged `[326,624,1286,2908]`：短请求结束后长请求是否仍能利用 value-row 并行。
4. 保持64核均衡三物理域作为主对照；只有有明确收益/扩展性疑问时才在32/48/80/96核补代表点。

各候选保持相同 gate、FP32 recurrent state、模型 projections/conv/norm、输出生命周期修复、实际 input IDs、sequence boundaries、prefix state。主 latency 关闭分阶段 instrumentation；诊断阶段报告 worker-time composition、wall critical path、调度开销，明确两者不是同一个量。

最先做的单因素 controls：共享短/focused scratch修复；原whole-head+tune7；value-row但重复准备（定量揭示重复工作）；bounded shared preparation+value-row；whole-head bounded preparation（分离chunk准备并行的效果）。如果 readout 占关键路径足够大，再单独测试 Delta 后 readout/outgoing 的异步分工。

## 7. 定位结论

当前 AMX complete core 已经是 canonical streaming，并非简单移植 GPU 的全局中间 tensor 管线。其主要结构欠缺是把 state-independent chunk 工作和 state-dependent 工作绑到 whole-head 顺序 task，未区分不同输入长度和 batch 下的任务供给；现有 tune7 主要优化 operand packing，而未改变这个并行结构。

从更新后的负载设计出发，最值得验证的是：有限窗口的独立准备、value-row 的独立 state ownership，以及对低任务供给采用分工而对高任务供给保持 streaming 的选择。是否能成为实质收益，必须由上述小矩阵对照和完整 core 计时确认。
