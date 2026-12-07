# Parameter-only GPU-flow KDA reference

This is our CPU port of the pinned SGLang GPU KDA graph, with local parameters exposed. It uses standard CPUBlas packing/AMX products and ordinary vector primitives. The installed SGLang CPU 0.5.22 runtime has no native binding for this GPU KDA path; our adapters use its actual extend/decode interface.

| Parameter | Default port | Frozen tuned reference |
|---|---:|---:|
| Chunk length | 64 | 64 |
| State value tile | 32 | 64 |
| Output value tile | 64 | 128 |
| Generic matrix N block | 64 | 64 |
| FP32 inverse-row padding | 0 | 16 |

The search covers 144 chunk/tile/block configurations and a 14-configuration padding-refined shortlist, for 151 distinct configurations overall. B1/1,286 and B1/6,843 select one global configuration. The short singleton, both equal/unequal B4 cases, and 32/48/80/96-worker budgets test its transfer. Every final case uses the frozen parameters.

Both references retain Q/K normalization, global prefix, 16-token inverse sub-blocks, full inverse/U/Z/end-key/correction tables, per-chunk BF16 memory snapshots, independent state/readout grids, and the original small-grid NT*H<=256 rule. Changes in block sizes and scratch leading dimensions preserve this computation. Our architectural AMX redesign is a separate existing C32/variant13 binary and was held fixed.

At 64 cores, parameter tuning gives 1.070x geometric-mean speedup over defaults across five prescribed geometries. The AMX redesign gives 1.430–2.765x over the tuned reference, with a 2.108x geometric mean. These are direct same-process complete-prefill ratios on the same CPU. Raw milliseconds are in [REPORT.md](../../../reports/kda_system/gpu_parameter_tuning_20261112/REPORT.md) and [complete_operator.csv](../../../reports/kda_system/gpu_parameter_tuning_20261112/complete_operator.csv).

The final study has 13 geometry/core cells and 39 accepted fresh-process observations. One entire 96-core unequal-B4 three-process cohort was replaced after an A/A failure, leaving 42 attempted observations; all original raw records are preserved. Every accepted process passes 5% A/A for all three implementations. Output allocation, normalization, exponentiation, coefficient construction, inverse/direct solve, packing, matrix products, readout, and state update lie inside the clock. Full-team state reset and warmups lie outside it.

Numerical/API validation contains 171 checks, including 144 configurations against independent FP64 recurrence. The 17 padding/source-copy checks preserve output and committed state bitwise. Eight calls through the real SGLang frontend validate raw gates, extend/decode, trained H32 ragged input, and snapshot guards. Final numerical comparisons have a largest normalized-RMS discrepancy of 0.35046%, within the 2% criterion.

The source derivation and parameter-only diffs are recorded in SOURCE_DERIVATION.json, PARAMETER_ONLY_DIFF.patch, PADDING_DERIVATION.json, and INVERSE_PADDING_ONLY_DIFF.patch under the report directory. SELECTED_PARAMETERS.json freezes the selected tuple and binary hash before final confirmation. BUILD/VALIDATION receipts, campaign plans, worker placement, raw calls, replica ordering, and standby restoration accompany it.

These workloads replay trained A3B layer-0 projected tensors using ServeGen sequence geometries. The 4,096 captured rows repeat for longer inputs. They measure the KDA numerical operator; GPU-device comparisons, original production payload replay, and full-model serving have separate boundaries.

Use local-machine tools and Docker for project execution, with cleared LD_PRELOAD. Benchmark workers require the full container affinity and physical-domain-balanced configuration. Use taskset -c 30 for single-core build/analysis work only. Preserve completed campaign plans, sources, binaries, and raw receipts. The evaluated tuning envelope is finite; its strongest eligible measured configuration is the baseline for the redesign.

The updated paper is [paper/main.pdf](../../../paper/main.pdf), with the three-level result, parameter table, GPU/CPU cost models, and pseudocode showing the preserved reference flow.
