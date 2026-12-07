# Baseline and mechanism review of the completed v10 experiment

Date: 2026-11-11. This is a derived interpretation of frozen v10 records; it does not change measured sources, libraries, plans or observations.

## What was compared

The completed experiment runs trained Kimi-Linear-48B-A3B-Instruct through SGLang on the same 64-core AMX CPU allocation, H32/D128. SGLang's KDA interface is replaced by our process-local CPU adapter. The reference is our CPU implementation, not an unmodified native SGLang CPU KDA or a GPU latency measurement.

Both reference A/A arms use the same current numerical core: BF16 Q/K/V, canonical persistent FP32 state, chunk32 AMX prefill and recurrent SIMD short-append/decode. Previously completed common correctness, scratch, layout, packing and output-lifetime repairs remain shared.

The original CPU gate preparation evaluates the actual model's unbounded softplus branch:
g = -exp(A_log) * softplus(FP32(raw_g) + FP32(dt_bias)).
It materializes separate full FP32 tensors for cast, bias addition, softplus and scaling. The materialization arm evaluates the same FP32 operations and order in freshly owned storage, leaving raw inputs untouched; its KDA core is unchanged.

The flow arm uses that same owned preparation and selects caller8 for the confirmed B1/H32/D128/64-thread one-token decode case, and balanced unsplit-head scheduling for checked ragged prefill. B4 decode retains the reference core.

## Attribution of the large prefill ratio

Combined B1 prefill wrapper speedup is 3.5248x. The wrapper includes preparation, numerical core and post-inner return/lifetime, while excluding projections, convolution, normalization, MoE and other model work.

Materialization alone gives 3.2778x wrapper speedup. B1 phase medians, cumulatively over the model's KDA calls, are:

| Phase | Original preparation + reference core (ms) | Owned preparation + reference core (ms) |
|---|---:|---:|
| Preparation | 184.622 | 36.980 |
| Numerical core | 57.736 | 60.767 |
| Return/lifetime tail | 92.921 | 0.728 |
| Complete wrapper | 334.913 | 96.090 |

These are separately aggregated medians; they need not add exactly. Reported speedups use each temporal round's matched arithmetic A/A midpoint and then a geometric mean, rather than dividing displayed medians.

The unchanged numerical core does not accelerate in this comparison (paired GM 0.9042x). The large wrapper gain therefore supports eliminating unnecessary full-size temporary materialization and lifetime, not a claim of 3.5x faster AMX matrix arithmetic.

For T4096/H32/D128 one activated FP32 gate occupies 64MiB. The separate three-process actual-softplus experiment records minor faults falling from approximately 65,540 to 16,385 per call, consistent with four full materializations becoming one. This is evidence of the storage intervention, not an isolated allocator/cache/DRAM latency fraction.

## Kernel execution comparisons with preparation held constant

The valid current contrast for execution redesign is flow versus materialization:

| Case and scope | Reference execution | Redesigned execution | Matched speedup |
|---|---|---|---:|
| B1 summed decode core | Model-team reference recurrence | Caller-participating persistent width8 executor | 1.6656x |
| B1 summed decode wrapper | Same owned preparation + reference | Same owned preparation + caller8 | 1.2638x |
| Ragged B4 complete-prefill core | Contiguous whole-head assignment | Balanced whole-head assignment | 1.2848x |
| Ragged B4 complete-prefill wrapper | Same owned preparation + reference | Same owned preparation + balanced | 1.0881x |

B1 decode core wins in all three temporal rounds (1.7407, 1.4944, 1.7763). The corresponding ragged prefill core ratios are 1.2537, 1.3425 and 1.2601. B1 prefill and B4 decode do not select a different core, so their incidental core ratios are not execution-design gains.

The decode comparison combines executor-width selection, independent pool lifetime and caller participation. The separate same-library clone-all/caller controls isolate the caller-role intervention at fixed width; their fresh B1 core ratios are 1.2128x without artificial idle and 1.7304x with the preselected idle condition. Do not attribute the entire 1.6656x to removing worker0 alone.

Caller8 uses the existing eligible submitting CPU for logical range0 and seven background workers. It retains eight logical work ranges and preserves the original 64-thread model team. The recurrence uses SIMD for a single-token state update; it does not force a matrix-tile AMX path onto small decode work.

For actual ragged prefill appends [326,624,1286,1860], C32 and H32, per-head chunk weights are 11,20,41,59. At P64, contiguous critical load is118 and the balanced assignment is70, the exact optimum in the constant-cost, unsplit-head assignment model. The complete-prefill timing also includes the unchanged1048-token continuation and non-assignment costs.

## Relationship to GPU versus AMX positioning

The architectural research question remains how KDA execution and operand production should be designed for AMX CPUs. Current CPU controls demonstrate useful execution redesign; they do not independently measure the penalty of mapping an audited GPU execution DAG onto AMX.

Audited current GPU implementations already fuse gate activation in kernel preparation/decode. FlashKDA also retains sequence/head state ownership in its second kernel. Consequently the unfused Python CPU gate expression is not a faithful description of modern GPU kernel design, and whole-head ownership alone is not a universal GPU/CPU distinction.

The useful architectural comparison concerns the costs and interfaces of implementing the same dependencies: GPU chunk-wide parallel preparation, device scheduling and resident fragment/TMA/TMEM mechanisms versus CPU SIMD operand production, memory-fed AMX tiles, cache/scratch lifetimes, critical worker load and model-runtime dispatch. A GPU-inspired CPU control must explicitly implement its chosen stage/task decomposition, share common CPU repairs and gate preparation, and report its overheads at the same boundary.

For the next primary comparisons, common owned gate preparation should be held equal when measuring core execution redesign. Storage optimization remains a separate useful ablation. The accepted frozen v10 run is retained unchanged; its short-decode materialization regression and all negative boundaries remain visible.

## E2E interpretation

Recorded combined E2E ratios are 1.1371x for B1 and 1.0513x for ragged B4. In B1, materialization alone slows the decode wrapper while substantial round1/2 model savings occur outside it. Those observations require focused outside-wrapper profiling and independent model-process confirmation before assigning all E2E gain to KDA optimization.

Evidence: plugin/kda_runtime.py, analysis.json, AUDIT.json and PHASE_ATTRIBUTION_20261111.json in this directory; ../caller_participation_20261110/REPORT.md; ../preparation_softplus_materialization_20261110/REPORT.md; research/kda_system/KDA_ALGORITHM_GPU_DESIGN.md.
