# AMX CPU KDA change log

This log separates the **active A3B serving baseline** from the experimental recurrent-core redesign. Add a row when changing a source file, activation path, workload contract, or result claim. Keep source hashes and raw receipts alongside new experiments.

| Date | Kind | Change | Active in latest A3B serving? | Validation / evidence |
| --- | --- | --- | --- | --- |
| 2026-11-11 to 2026-11-16 | Research candidate | AMX-aware recurrent core in `cache_tuning_20261111/kda_cache.cpp`: state-conditioned correction, local scratch, and cache/worker controls. | No | `cache_tuning_20261111/CACHE_MODEL.md`; original server-side campaign receipts |
| 2026-11-27 to 2026-11-28 | Baseline engineering | FP32 short-convolution weights, direct CPU implementation, fused prefill SiLU/BF16 writeout, and reserved gate/output-norm buffers. | Yes, via the GPU-flow wrapper | `gate_prealloc_20261128/README.md` and local validation scripts |
| 2026-11-28 | GPU-flow CPU baseline V5 | Fixed C64 port and a single C++ operator between input and output projections. Preserves the GPU prefill factorization and separate state/readout stages. | Frozen predecessor | `gpu_graph_cpu_baseline_20261128/BASELINE_REPORT_CN.md`; 8 staged checks, K3 layer check, A3B serving smoke |
| 2026-11-29 | Baseline engineering | Reuse caller-owned A3B BF16 MoE scratch across sequential layers; retain original GEMM path and default expert chunk choices. | Yes | `moe_workspace_20261129/A3B_MOE_AUDIT_CHUNK_TEXT_20261129.md`; bitwise MoE checks and serving text comparison |
| 2026-11-29 | Baseline engineering | Reserve and touch a bounded large-activation pool before A3B forward; reuse blocks across layers. | Yes | `allocator_reuse_20261129/ALLOCATOR_REUSE_REPORT.md` and `E2E_CORRECTNESS_REPORT.md` |
| 2026-11-30 | Source publication | Snapshot the active source, optional AMX candidate, build/validation scripts, and scope documents in this fork branch. | Source snapshot only | Byte-for-byte comparison for the six active module directories; candidate has one blank-line whitespace normalization; no new performance campaign |
| 2026-11-30 | GPU-flow CPU baseline V6 | Repair prefix layout, remove redundant gate storage and dead branch, match GPU diagonal branch structure, reuse inter weighted-K pack and small-grid inverse conversion. Profile A3B 8K with the existing MoE and activation workspaces. | Historical V6 campaign | `gpu_graph_cpu_baseline_v6_20261130/BASELINE_8K_BREAKDOWN_CN.md`; 9 wrapper checks, 5 FP64 core checks, 6 real 8K serving requests |
| 2026-11-30 | GPU-flow CPU baseline V7 | Confirm V6 square sums already use AVX-512; vectorize only the scalar FP32 scale and BF16 output conversion. Preserve GPU-flow graph and bitwise outputs/state. | Yes, V2 baseline arm | `gpu_graph_cpu_baseline_v7_20261201/V7_BASELINE_CHECK_CN.md`; 6 bitwise core cases |
| 2026-11-30 | AMX core normalization | Replace the serial Q/K FP32 sum chain with 16-lane AVX-512 accumulation; keep the C32 state graph unchanged. | Yes, V2 AMX arm | `avx_norm_v1_20261201/VECNORM_CHECK_CN.md`; isolated numerical and A/A checks |
| 2026-11-30 | A3B serving V2 | Route the one-call KDA operator to V7 baseline or vector-normalized AMX core. | Yes, current opt-in A/B serving path | `gpu_graph_ab_v2_20261201/INTEGRATION_8K_CN.md`; 7 operator cases, 6 paired 8K requests, 32-token smoke |
| 2026-11-30 | A3B 4K core occupancy | Measure process CPU time and each pinned worker's scheduler runtime under the V2 baseline and AMX binaries. | Diagnostic only | `core_occupancy_20261201/CORE_OCCUPANCY_4K_CN.md`; 3 processes, 12 A/A windows each |
| 2026-12-01 | Research scope decision | Focus on head-owned simplified recurrence and shared preparation with value-row parallelism. Stop gate-stage fusion: its 4K A3B layer and e2e-prefill gains were not stable, and its strict real-input numerical target was missed. Retain the isolated implementation as a negative ablation. | No; fusion remains opt-in only | `cooperative_head_20261130/fused_gate_20261201/REPORT_CN.md`; `cache_tuning_20261111/INTRA_HEAD_PARALLEL_PROPOSAL_CN.md` §5 |
| 2026-12-01 | Three-arm A3B serving ablation | Measure GPU-flow V7 → head owner → two-core shared-preparation team on 4K/8K input and 32-token generation, with seven metrics and selected-layer phase breakdown. Main measurement changes the recurrent graph and its required gate-prefix preparation; MoE and pool stay on the same route. | Isolated opt-in experiment; no default route change | `head_graph_ablation_20261201/REPORT_CN.md`; three independent model loads, 36 paired main requests and 18 detailed diagnostic requests |

## Research updates on 2026-12-02

| Kind | Change | Validation / evidence |
| --- | --- | --- |
| Temporary-buffer reuse | Persist native-worker preparation, per-value-width row scratch, private prepared capacity, caller metadata and barriers; retain required tail fills and brgemm release. Add private-window mode to the cooperative candidate. | [Allocation fix](intra_head_allocation_fix_20261202/evidence/REPORT_CN.md): 384 bitwise comparisons, zero steady scratch growth, paired serving and output-ID records |
| Consumption/cache diagnosis | Save consumption-size probes, C16/32/64/128 × W1/2/4/8/16 replay, state cache-conditioning controls, and GPU/CPU pipeline-source audit. | [C/W report](state_io_cw_study_20261202/evidence/REPORT_CN.md), [origin audit](pipeline_origin_audit_20261202/README_CN.md); logical state passes remain unchanged by W |
| Three-step prefill ablation | G→serial head/W1→serial head/W8→two value workers/W8, with common serving stack and frozen AMX decode; include matched-C64 core control and direct cumulative contrast. | [Report](three_step_ablation_20261202/evidence/REPORT_CN.md): 3 loads, 108 main requests, identical output IDs; all core contrasts exceed the 5% maximum A/A gate |
| Publication | Save experiment scripts, generated source and 39 frozen source/build/fixture inputs with SHA256 inventory. | [Publication notes](three_step_ablation_20261202/PUBLICATION_CN.md); execution, builds and validation require Docker |

## Decode update on 2026-12-02

| Kind | Change | Validation / evidence |
| --- | --- | --- |
| Decode baseline repair | Replace serial/copying short conv and eager gate/output norm with three AVX-512 parallel stages, cached FP32 constants, fixed worker scratch and caller-owned buffers. Retain BV32 grid and both BF16 boundaries. | [Decode study](decode_custom_20261202/README_CN.md); 687 primary numerical checks; strict historical 32-step check passes 58/60, with convolution BF16-rounding exceptions preserved |
| CPU decode design | Implement same-grid row/algebra/unroll ablations, whole-head vertical fusion, and B1 RV64 local synchronization control. Select FuseRow1 for serving; algebra/unroll2 has weak cold-cache benefit. | [Report](decode_custom_20261202/evidence/REPORT_CN.md); six cold processes, 2484 A/C/A triplets; wait policies reported separately |
| Decode serving verification | Fix launch affinity restoration, readiness-after-warmup, B-specific workspace warmup and equal 32-slot admission capacity; verify actual B1/4/8/16 pure decode geometry. | Three loads, 108 main cohorts, 783 requests, identical 32 output IDs; operator 1.33–1.44× is diagnostic because A/A exceeds 5%; no stable E2E gain established |
| Source/evidence publication | Save generated serving route, numerical exceptions and isolation, raw traces, frozen plan/input IDs, native/dependency hashes and evidence inventory. No default production route replacement. | [Publication notes](decode_custom_20261202/PUBLICATION_CN.md); all builds, tests and analysis performed in Docker |

## Last completed correctness checks

- V2 passed seven complete-operator cases. The V7 baseline remains bitwise equal to V6 on checked inputs; A3B 8K serving returned the same token ID across all paired arms, and the 32-token smoke returned identical token sequences and text in baseline→AMX→baseline order. See `gpu_graph_ab_v2_20261201/INTEGRATION_8K_CN.md`.
- V6 passed nine unified-operator cases and five independent FP64 core cases; the 8K A3B serving profile completed six requests with identical output token ID 288, two 4K EXTEND calls per request, one selected-layer KDA/MoE call per EXTEND, and zero activation-pool misses. See `gpu_graph_cpu_baseline_v6_20261130/BASELINE_8K_BREAKDOWN_CN.md`.
- The frozen GPU-flow wrapper passed eight staged prefill/decode cases with bitwise output, convolution-state and KDA-state equality against the staged CPU reference. The K3 real-weight layer check passed its documented numerical tolerance.
- The MoE workspace passed its BF16 reference and poisoned-scratch checks; tested A3B serving prompts produced identical text with and without that workspace.
- With the bounded activation pool enabled and disabled, short answers and a roughly 6.6K-token long-text retrieval/summary prompt produced identical text. Fixed 128-token and 6843-token inputs each generated 64 output tokens with **64/64 identical token IDs**. The 6843-token request crossed the 4096-token prefill-forward boundary and continued through decode. See `allocator_reuse_20261129/E2E_CORRECTNESS_REPORT.md`.
- These checks validate the named configurations. They do not establish correctness for concurrent model forwards, quantized A3B, speculative decoding, or other model geometries.

## Publication checks on 2026-11-30

The checks below ran inside the existing `amx-a3b-bench` Docker container against the server source copied into this branch. The six active module directories were compared byte-for-byte by `rsync -ainc` after transfer. The optional `kda_cache.cpp` has one blank-line whitespace normalization in the published copy.

- `gpu_graph_cpu_baseline_20261128/validate_baseline.py`: `GPU_GRAPH_CPU_BASELINE_VALIDATION_COMPLETE 8`.
- `moe_workspace_20261129/test_extension.py`: four BF16 cases equal with max absolute difference 0, stable workspace pointer, and insufficient capacity rejected.
- `allocator_reuse_20261129/test_pool.py`: `POOL_TEST_OK`.
- All published Python files parsed successfully. The new optional `cache_tuning_20261111/build_frozen.py` was not part of the original serving campaign.

## Reporting boundary

Report KDA performance in this order: `prefill-kernel`, `prefill-KDA-layer`, `e2e-prefill`, `decode-kernel`, `decode-KDA-layer`, `e2e-decode`, `e2e-total`. The exact timer definitions are in [METRIC_CONTRACT.md](METRIC_CONTRACT.md). Keep the GPU-flow port, MoE workspace, and activation pool fixed when measuring an AMX recurrent-core candidate.
