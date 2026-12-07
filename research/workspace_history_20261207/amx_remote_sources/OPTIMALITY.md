# AMX KDA：模型指导的新优化与完整配置验证

## 设计及理论边界

研究对象是 Kimi K3 中 Kimi Delta Attention（KDA）的 outgoing recurrent-state update：`S_out = S_in diag(d) + Delta^T W`。这里 Delta 已由前面的求解路径产生，W 是 key 经 channelwise gate 尾积加权后的矩阵。它不是 CACPU 所针对的 causal softmax attention；完整混合模型仍有其他注意力和计算路径。GPU 示例是被检查源码的结构模型，没有 GPU 延迟对照或 H20 性能结论。

GPU 模型按 cooperative value tiles、寄存器/shared-memory residency、fragment interface 和矩阵/向量执行建模。AMX CPU 模型按工作线程任务数、BF16 operand producer、FP32 canonical state、scratch 和 BRGEMM interface 建模。CPU 的 task cost 包含 `uW*C*Dk + uDelta*C*v + uS*v*Dk + uM*C*v*Dk + call`。拆小 value rows 可以填满核，但每个 tile 都重复产生 W 和调用 BRGEMM。不同 value rows 的状态写入互不重叠，不需要 reduction；每个 tile 内的 chunks 仍严格按时序执行。

旧固定 C64/whole-head outgoing 和 C32 core 没有最优性保证。限定 effective rates 不变时，value-row crossover 接近 `v = B*H*Dv/P`；完整 core 的每 token 成本增加求解项，可写为 `c0 + gamma/C + nu*C`，条件驻点是 `sqrt(gamma/nu)`。离散波次、padding、缓存接口和形状变化使这两个连续推导不能直接给出实际最优。

新实现 `kda_optimality_impl.inc` 有三项可独立开关的改变：

1. Outgoing 专用 scratch；完整 chunk 覆盖 operand，tail 显式补零。保留每 worker 分配。
2. Delta 和 incoming state 的 16x16 register transpose/pack，用连续 load/shuffle 替换逐 channel gather。
3. 将 reverse gate scan 的 odd/even 两行在同一 SIMD block 处理，直接 BF16 interleave，去掉完整 FP32 odd-row staging；运算顺序和 canonical FP32 state 保持不变。

Outgoing 在 `C={16,32,64,128}`、`v={16,32,64,128}` 的 16 个配置中选择。独立合成校准每个 P/C/v 的三个非负 setup/chunk/token 系数，预测静态 assignment 的 critical path。policy 在 evaluation 前冻结。它是这个**有限校准目标的精确最小值**，不是所有 kernel 的理论最优，也不一定是网格的实测最优。新 complete core 的 tune7/C32/SIMD 策略另外验证，没有把 standalone value tiling 自动移植到完整 Delta 求解。

## 实验与结果

所有实验在 `amx-explore` Docker 中进行，`LD_PRELOAD` 清空以避免不正确的 Intel OpenMP affinity。32/48/64/80/96 个物理核按三个物理域均匀分配；Docker affinity 不表示 host 隔离。99 个新计时进程，288,138 个原始 timing windows，41,286 个 process medians，均在 `reports/kda_system/optimality/`。原始 source、binary、policy 和历史 timing 保留。

- 图像：7 个 trained input 几何 x H12/24/48/96 x 5 core budgets = 140 cells。每个 cell 测全部 16 个 outgoing 配置。
- Stress：T17/65/257 tails、T2049 burst、ragged T33+257+513，共 100 cells，也遍历全网格。
- 各 cell 使用 3 fresh processes、2 warmups、7 randomized windows。另有 AMX-disabled BF16 控制、同方向 W/Delta 的完整 2^2 materialization、scratch/transpose/pair 的完整 2^3 factorial，以及 core 的 4 chunks/8 mechanism combinations。
- Complete trained K3 dense decoder layer0：3 image captures 加 retained-state replay，32/64/96 核，每种 3 processes、1 warmup、3 windows。它是最大完整 trained 计时单位，没有完整模型生成或 SLO 结论。

| 比较对象 | 图像 speedup GM | 范围 | 三进程均 >=1.30 的 cells | Median 回退 |
|---|---:|---:|---:|---:|
| CPU16，含原 Direct16/32/64、materialized、ISA cap、FP32/SIMD | 1.484 | 1.137–2.571 | 103/140 | 0 |
| 同样精简 scratch、常规 scan/gather、全 16 配置实测最小值 | 1.159 | 0.842–1.528 | 20/140 | 11 |

后一组是独立 follow-up：冻结 model/candidate 不变，让基线也充分调参，两方同 fresh process 计时。它不能与前一 campaign 的 timing 混合。真正较强的证据区间是 H96：32/48/64/80/96 核的 GM 为 1.450/1.336/1.301/1.298/1.207；H12 只有 1.013–1.086。不能把旧实现多余 scratch 的收益全部包装成 AMX 独有机制。

Held-out 图像预测 median APE 10.149%；selected/measured-grid-oracle regret median/p95/max 为 1.000/1.145/1.417。Stress 对 uncapped envelope 有 7 个回退。完整 core 相对旧 policy 为 1.002–1.131，完整 layer 为 0.906–1.072，有实际回退。最终论据是条件性的 kernel improvement，不能声称普遍最优或显著完整 layer 提升。

核数绝对 latency、full-grid cells、mechanism combinations、core/layer 结果与所有 process ranges 在 CSV/JSON 和 paper appendix 中保留。主文用原始毫秒展示比较，不用 speedup 替代 scaling；当前 image aggregates 在 48 核后没有持续下降。任务粒度和开销模型能够解释可检验的趋势，但没有新 perf/cache 证据，不能将这个现象直接归因于 NUMA/LFB/DRAM saturation。

## Correctness 与 dispatcher

独立 FP64 recurrences 的 540 checks、实际安装 SGLang process-local extend/decode wrapper 的 39 checks 通过；共享 C16/32/64 下的 whole-head format controls 与原实现 bitwise 相同；row tiling 和新 C128 使用声明的 2% normalized RMS gate。检查包含非零状态、tail、empty/ragged、padding、continuation、causality、mutation 前 rejection。原 serving container/adapter 不改。

原始 Python model scan 的 cold selection 为 0.236–3.014 ms，足以超过小 kernel。新增 `optimality_dispatch_fast.py` 利用等长 sequence task runs 的前缀和及边界，使 work metadata 计算为 O(B)，不展开 H*rows 的 tasks。87,975 次 work/choice 等价检查通过，policy/source hashes 明确保留。相同 5 个形状的 cold selection 为 0.050–0.130 ms，cached lookup 为约 0.000086–0.000092 ms。报告不含 cu extraction、library loading、scheduler、HTTP 或 kernel；kernel timing 仍明确排除 selection。不能把 caching 当作首次请求零开销。

## FSA 对标及贡献边界

FSA 通过 grouping 填充 GPU matrix tiles，同时计算 gather/buffer/reduction 代价。本工作同样必须计入 regrouping 的成本：重复 W producer 和 AMX calls。KDA disjoint value rows 不需 reduction，CPU operands/state 又不等于 GPU fragments。Row tiling、transpose、packing、标准 longest-first scheduling 都是已有方法；贡献应落在 channelwise recurrent operator 的 AMX interface 和经过强控制验证的条件选择。论文没有证明这些通用技巧本身首次出现。

## 重现

全部命令在 Docker 里执行，并清空 preload：

```sh
docker exec amx-explore bash -lc 'cd /workspace && LD_PRELOAD= python research/kda_system/build_optimality.py'
docker exec amx-explore bash -lc 'cd /workspace && LD_PRELOAD= python research/kda_system/optimality_validate.py'
```

如需重跑计时，依次运行 `optimality_run.py`、`optimality_supplement_run.py`、`optimality_layer_run.py`、`optimality_lean_run.py`，不得并发。`optimality_serving_check.py` 验证 installed wrapper；`optimality_dispatch_fast.py` 验证 equivalent dispatch 并测 metadata overhead。现有结果的审计/渲染/论文构建使用 `finalize_optimality.py`，不会重跑或重新拟合 kernel benchmarks。

PDF：`paper/main.pdf`；主文 8 页以内，完整结果、模型假设和历史 campaign 放 appendix。artifact：`reports/kda_system/amx_kda_icml_artifact.tar.gz`，不含大模型 weights/trace tensors 或编译 binary；配置/源码/provenance/数值结果随包发布。
