# KDA on AMX CPUs — research update, 2026-11-27

This is an incoming result bundle for the KDA writing project. Measurements and the working draft came from the separate `amx-auto-research` project on the AMX server. The current draft PDF uses ICML 2026 preprint style; this repository targets ICML 2027. The PDF is a working source for curation and rewriting.

## Research question and current design

The goal is to justify a careful Kimi Delta Attention (KDA) redesign for AMX CPUs, starting from a correct CPU port of the GPU dataflow. The GPU-style port exposes sequence parallelism through state-independent chunk transformations, but on this CPU its inverse, exported intermediates, operand preparation, and per-stage work compete for a small matrix-register bank and private caches. The final KDA core instead assigns each request/head to an owner, solves the recurrence directly from the incoming state, reuses incoming-state products, and keeps feedback live in registers/cache. Chunk size is tuned for the owner and finite worker capacity. The baseline in the comparisons below is the *locally tuned GPU-flow CPU port*, with CPU bridge and model settings shared between arms.

A separate four-tap depthwise short convolution runs before the KDA recurrence in both trained Kimi checkpoints. A3B uses one packed QKV convolution per KDA layer; Kimi-K3 layer 0 calls Q, K, and V separately. Both checkpoints specify `short_conv_kernel_size=4`. A3B's 12,288 logical channels arrive with a 12,576-element token stride; its recurrent convolution state is BF16. The trained K3 layer replay uses packed 12,288-channel calls and FP32 state. The direct CPU implementation reads the padded A3B layout without repacking input, walks contiguous channels, packs FP32 weights once, handles causal history, and chooses work grain from token count, batch size, and stride. A depthwise four-tap operation has little AMX matrix-tile reuse; this design targets vector/cache access and the reference path's per-sequence grouped-convolution setup and FP32 history materialization.

## Evidence completed

All runs used the 120-core Intel Xeon 6982P-C AMX server, 64 pinned CPU workers, and the `amx-a3b-bench` Docker container. A3B is `Kimi-Linear-48B-A3B-Instruct` at revision `e1df551a447157d4658b573f9a695d57658590e9`; the trained K3 layer uses `moonshotai/Kimi-K3` at revision `f831ab66814297da540d832a5235f8e904f29d06`.

- **Correctness bridge and convolution:** The direct convolution passed 84 semantic cases covering windows 2–5, packed/padded prefill and decode, ragged sequences, initial history, BF16/FP32 states, and continued decode. State matched exactly; maximum prefill output absolute difference was 0.00024414. In full A3B serving, convolution-only output token sequences matched the baseline in 57/57 requests.
- **Complete KDA prefill:** Across five retained A3B geometries at 64 workers, the final AMX core has a 2.11× geometric-mean complete-call gain over the tuned GPU-flow CPU port (case range 1.43–2.77×). The attached `core_prefill_table.tex` gives tuned-port and final milliseconds for each case.
- **Core design ablation:** On three trained A3B first-KDA-layer operand geometries, complete-call port-to-final gains are 2.431× (M/B1), 1.593× (L/B1), and 2.526× (ragged M/B4). The port-to-owner C64 comparison makes the largest measured change and alters the dataflow jointly; chunk and local register/cache changes are smaller and workload dependent. See `core_complete_call_ablation.md`.
- **Earlier propagation check:** The previous A3B core-only serving replay has a 2.069× selected prefill recurrence-core ratio, 1.006× complete prefill-layer ratio, and 1.027× E2E-total ratio across 18 geometry-matched case/load cells. The trained K3 layer core-only replay has a 2.438× core geometric mean and 1.018× complete-layer geometric mean across four cases. These results motivated optimizing work around the recurrence.
- **Direct short convolution:** The isolated padded A3B B4 prefill operator changed from 211.36 to 43.03 ms (4.91×); padded B4 decode changed from 1.913 to 0.619 ms per call (3.09×), and padded B8 decode from 2.069 to 0.811 ms (2.55×). These are synthetic operator measurements. The trained K3 layer, with its final recurrence held fixed, gains 1.074× across three complete prefill-layer cases and 1.532× in four-sequence one-token replayed decode. Its long-prefill convolution ratio spans 7.20–18.72× across processes, so the per-case range matters.
- **A3B factorial serving:** Six frozen workloads, 128 generated tokens per request, five arms (two references, core only, convolution only, both), and three independent model loads produced 90/90 main cohorts. The two references match in actual forward geometry for all 18 case/load cells. Each direct-convolution arm dispatches the direct implementation in all 20 KDA layers per forward.

### Seven-metric A3B factorial

Each number is the geometric mean of within-load reference A/B mean divided by candidate time. The selected layer is decoder layer 1. Local kernel/layer and the paired E2E columns below use cells with the same actual reference A/B/candidate forward sequence. The prefill/decode E2E phases are median-request event intervals; kernel/layer times are cumulative cohort clocks.

| Metric | Core only (18/18) | Conv only (17/18) | Both (18/18) |
|---|---:|---:|---:|
| prefill-kernel | 2.138× | 1.035× | 2.051× |
| prefill-KDA-layer | 1.069× | 1.456× | 1.548× |
| e2e-prefill | 1.047× | 1.364× | 1.536× |
| decode-kernel | 1.133× | 1.131× | 1.296× |
| decode-KDA-layer | 1.021× | 1.144× | 1.160× |
| e2e-decode | 1.041× | 1.130× | 1.101× |
| e2e-total | 1.032× | 1.206× | 1.240× |

The convolution-only recurrence implementation is unchanged: its kernel-clock ratios are null controls that can reflect cache or run variability. Its 17/18 result is a geometry-matched subset, not a complete-matrix estimate. The excluded first-load B8 convolution-only cohort split one sequence from seven, changing decode from 128 to 254 actual forwards. The full 18-cell *as-served* E2E-total ratios, which retain that scheduling outcome, are 1.032× (core only), 1.204× (convolution only), and 1.240× (both). Convolution-only generated content matches baseline in 57/57 requests. Core-only and joint arms each match in 24/57; output-path changes limit causal attribution of their E2E differences.

An independently instrumented B4 diagnosis assigns 51.2–51.6% of baseline layer-1 prefill to convolution. Direct convolution is 4.414–5.436× faster there. Substituting only that change into an Amdahl layer model predicts 1.662–1.717×; the separately measured, uninstrumented paired B4 prefill-layer ratios are 1.626–1.871×. The diagnosis clocks are excluded from the seven-metric table.

## Scope for the writing project

- K3 results are for a trained dense decoder layer 0. Its one-token replay uses the layer harness's prefill-style convolution call. No K3 full-model serving or E2E result is available.
- The measured convolution fast path is window 4. A generic window ≥2 path passed semantic tests; another trained model window would require its own performance sweep and checkpoint validation.
- The six A3B serving loads are the retained ServeGen-derived geometries. They use fixed token budgets and deterministic proxy text; they do not reconstruct native production prompts or image inputs.
- The latest factorial gives a direct core × convolution ablation, cost-model check, 64-worker hardware rationale, output-ID audit, and local-to-global seven metrics. Per-case milliseconds, paired ranges, A/A controls, and the full execution-geometry audit are in the attached reports.
- The attached 28-page PDF is the current working manuscript, including appendices. The ICML 2027 paper project in this repository currently contains the official template, which specifies an eight-page submission main body and required AI Use and Impact Statements.

## Attached evidence

| File | Purpose |
|---|---|
| [core_prefill_table.tex](core_prefill_table.tex) | Five-case complete KDA prefill table versus tuned GPU-flow CPU port. |
| [core_complete_call_ablation.md](core_complete_call_ablation.md) | Complete-call core ablation and trained K3 core-only layer table. |
| [core_only_seven_metrics.md](core_only_seven_metrics.md), [core_only_seven_metrics.json](core_only_seven_metrics.json) | Earlier audited A3B core-only serving replay. |
| [short_conv_operator_benchmark.log](short_conv_operator_benchmark.log) | Semantic suite and isolated operator timings. |
| [k3_short_conv_summary.md](k3_short_conv_summary.md), [k3_short_conv_summary.json](k3_short_conv_summary.json) | Three-process trained K3 convolution and complete-layer results. |
| [a3b_factorial_summary.md](a3b_factorial_summary.md), [a3b_factorial_seven_metrics.json](a3b_factorial_seven_metrics.json) | Latest per-case seven metrics, process ranges, output audit, and actual forward geometry. |
| [a3b_factorial_manifest.json](a3b_factorial_manifest.json), [paper_table_receipt.json](paper_table_receipt.json) | Frozen serving-source and paper-table provenance. |
| [working_draft_icml2026_style.pdf](working_draft_icml2026_style.pdf) | Current complete working draft, for review and ICML 2027 rewrite. |

The full source code and experiment directory remain in `amx-auto-research` under `research/kda_system/short_conv_20261127/` and `reports/kda_system/short_conv_20261127/`. The published factorial JSON records the final analysis-script SHA-256; the campaign manifest records the frozen serving plugin and binary hashes. Its `new_source_sha256.analyze_serving.py` value is the initial campaign snapshot, while the final analyzer was expanded afterward to report geometry-matched subsets and as-served E2E separately.