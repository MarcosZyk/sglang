# KDA preparation / consume 机制来源核查

核查日期：2026-12-02。范围为仓库 GPU 原始 Triton 路径、AMX Docker 内 GPU 代码快照，以及 CPU baseline/实验入口。仅源码核查，没有执行 GPU kernel，也没有新增性能数据。运行时源码采集脚本在 Docker 内执行，未更改 serving 路由。

结论：GPU 已有“先独立构造 chunk 中间量，再沿 chunk 连续递推 state”的阶段划分。CPU head-owner baseline 逐 chunk 完成计算，没有启用 W>1 的准备窗口。后来的 head 内多核设计已明确规定并实现 W 窗口；当前 C/W 扫描是在这个实验框架内调配置。已有实验入口与默认启用是两件事。

## 1. GPU 原路径中的相似机制

仓库原始入口是 `sglang/python/sglang/srt/layers/attention/linear/kernels/kda_triton.py` 的 `extend → chunk_kda`。其 `fla/kda.py::chunk_kda_fwd`（仓库行853）固定 chunk_size=64，并按以下依赖执行：

1. chunk-local gate cumsum。
2. `chunk_kda_fwd_intra` 为各 chunk/head 并行构造 Aqk、Akk 及 w/u/kg 等中间量。
3. `chunk_gated_delta_rule_fwd_h` 按 sequence/head/value tile 顺序推进各 chunk 的 state，生成 h snapshots 与 v_new。
4. 独立 output kernel 使用 h/Aqk/v_new 等中间量计算输出。

AMX Docker 内的 GPU 文件已移动到 `sglang/kernels/ops/attention/fla/`，版本细节有所演进，但仍保持上述分阶段结构。采集的 [chunk_kda_fwd](evidence/gpu_runtime/kda.py#L1147) 在行1220调用 intra、1235调用 state recurrence、1251调用 output。小 grid 下另有 diagonal/recompute 融合 heuristic；这改变准备阶段内部的 kernel 融合，不是 CPU 的 W 窗口。

[intra](evidence/gpu_runtime/chunk_intra.py#L914) 的 grid 以 NT 和 head 为维度；准备结果的存储覆盖该调用的所有 chunk，随后才进入 state kernel。这里没有“CPU cache 能容纳多少个 chunk”意义上的 W1/W4/W8 参数；不能将 NT、chunk_size或Triton num_stages改称同一个 W。

[state kernel](evidence/gpu_runtime/chunk_delta_h.py#L102) 从 initial_state 加载到 b_h1/b_h2 等 FP32 kernel 局部累加变量（行149），然后在 `for i_t in range(NT)`（行167）内连续更新。它不会每个 chunk 都从 initial_state 重新加载工作 state。每 chunk 仍写出 h snapshot（行171）供后续 output kernel 使用，结束时写回最终 state。代码层面的局部变量驻留不等于已用 profiler 证明“硬件绝无 register spill”。

因此 GPU 确实已有连续消费与工作 state 局部复用的结构，但其全序列中间量、state snapshot和单独readout安排，与 AMX streaming 图不同。

## 2. CPU preparation 与 GPU preparation 并非一一对应

GPU preparation 会先做块内三角变换并构造 w/u，u可以依赖V，但不依赖incoming recurrent state。state kernel随后使用这些变换后的 operands。

CPU cooperative preparation 生成 rb/coeff/a/wb/tail，只有 Q/K/g/beta 依赖；FP32 direct triangular solve 放在 consume 内，使用当前 state 的 incoming prediction。CPU不物化GPU形式的完整w/u和每chunk h snapshots，而是在同一次consume中完成readout与state update。

相似之处是“独立 chunk 工作提前、state 依赖部分顺序推进”；并非完全复用GPU算图或相同buffer方案。因此前面的CPU state打包/衰减占比和缓存干预数据，不能外推为GPU的state I/O占比。

## 3. Head-owner 默认路径实际启用了什么

固定 CPU [selected_runtime](evidence/cpu/selected_runtime.py#L30) 选择 `kda_cache.reference` 或 `balanced`，传入 C32/mode7/tune447，没有 window 参数。mode7 对长 prefill 选择 canonical mode8。

[reference 的 owner loop](evidence/cpu/kda_cache.cpp#L310) 以 sequence/head 为任务，逐 chunk 完成 normalization、incoming、coefficients、solve、output、weighted K和state update。部分准备动作夹在消费步骤之间；不是“先完整准备 W 个 chunk，再连续消费 W 个 chunk”。仅在粗粒度上可视为 W1，并不意味着其指令顺序与 cooperative private W1 完全相同。

完整 graph 的 [AMX arm](evidence/cpu/kda_graph_ab_v2.cpp#L79) 同样派发到 `kda_cache_vecnorm.reference/balanced`，C32/mode7/tune447。

同一源文件确实早已提供单独的 `kda_cache_prefill::window_prefill`，并注册为 `kda_cache.prefill`（行1803）。这说明窗口实现早就存在，不能据此推断 reference/balanced 默认调用了它。

以上是所核对的固定 AMX baseline 入口，不是对所有可能的外部启动脚本或某个未审计运行中服务的全局路由声明。

## 4. Head 内多核方案是否已设计窗口

是。用户分支方案的 [统一抽象](evidence/cpu/INTRA_HEAD_PARALLEL_PROPOSAL_CN.md#L42) 已写明：

> 先并行 Prep W 个 chunk（Phase A），同步一次，再沿 V 维并行流式更新这 W 个 chunk 的 state（Phase B）。

并把 pv/window/sync_scope/prep_mode列为参数；[Baseline表](evidence/cpu/INTRA_HEAD_PARALLEL_PROPOSAL_CN.md#L55) 是 pv1/W1/replicated，并提到旧window_prefill已有实现雏形（行65）。

当前 [cooperative_head.inc](evidence/cpu/cooperative_head.inc#L306) 明确实现：

- prep_mode1：private W1，每个rank复制准备，逐chunk消费。
- prep_mode2：private window，先准备本窗所有chunk，再顺序消费（行317）。
- prep_mode0：shared window，各rank分摊准备，team barrier后消费（行337），另有global模式。
- pv/window/scope/prep_mode均由调用者显式传入，没有无需配置就自动挑选“最优W”的机制。

隔离 [serving graph builder](evidence/cpu/experimental_graph_builder.py#L36) 新增实验variant，显式调用 `kda_cache_team.prefill(C32,pv2,W8,team,shared)`；原baseline与decode仍走原入口。W8是在这个实验路由中选定的preset，并非baseline的默认值。

所以当前工作可以称为“既有窗口化 head 内并行框架的配置与实现调优”。从原head-owner baseline切换到这个框架仍然是一次调度改造；不能说原baseline只是把一个已有默认W数值调大了。

## 5. 顺序窗口与真正异步流水线

| 路径 | 准备 / 消费安排 | 有显式 CPU W窗口 | 跨阶段执行重叠 |
|---|---|---|---|
| GPU chunked prefill | 整次调用的chunk中间量准备 → state kernel连续递推 → output | 无该含义的W参数 | 这些依赖kernel依次调用；Triton内部software pipeline另论 |
| CPU head-owner baseline | 每head逐chunk完成计算 | 无W>1准备窗口 | 无显式prepare/consume重叠 |
| CPU cooperative 实验 | 准备一窗 → private消费或barrier后消费一窗 | 有，调用者传W | private同worker顺序执行；shared跨rank局部时序另论 |
| 显式异步生产/消费流水线 | 消费上一窗时生产下一窗 | 需要专门调度与buffer协议 | 当前没有实现独立producer/consumer的固定重叠方案 |

shared双缓冲允许快rank在慢rank仍消费时开始下一窗准备的局部时序交叠，但它不是独立producer持续准备、consumer持续消费的设计，也不能直接采用阶段取max模型。private A8同worker明确顺序准备/消费，完全没有这种重叠。

## 6. 设计叙述建议

已有 GPU chunked KDA 与 head 内多核方案均采用独立 chunk 工作和有 state 依赖的递推工作的阶段划分。AMX 实验将这种划分落实为受 CPU 缓存容量约束的有界窗口，并保持原 streaming 图的直接三角求解及即时输出/state更新。当前研究重点是 C/W、准备复制或共享方式、同步范围及 workspace复用的联合调优；不是声称首次提出 preparation/consume 划分，也不是声称默认head-owner已经启用多chunk窗口。

## 证据范围

- 运行时源码快照与完整 SHA256： [receipt.json](evidence/receipt.json)。
- Docker image ID：sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503。
- Docker runtime是无distribution metadata的源码快照，不能给出可靠wheel版本号；GPU文件hash用于精确标识。
- 本地sglang仓库检查时HEAD为c2b656c074281b016cec994672ee445ed849f524。运行时GPU文件与本地旧路径版本并不相同，本文分别标识。
- 本轮没有编译/运行GPU kernel，未改变default CPU派发或生产代码。
