# KDA on AMX CPUs — common-convolution baseline retest (2026-11-27)

This append-only update supersedes the short-convolution paper positioning and the layer/E2E propagation numbers in [the earlier update](../20261127_kda_amx_progress/README.md). That entry remains as a historical record. The experiment source is `amx-auto-research` on the AMX server; the PDF is an ICML 2026-style working manuscript for the ICML 2027 writing project.

## Scope

The academic kernel contribution remains the KDA recurrence redesign: request/head ownership, direct incoming-state-conditioned correction solving, shared incoming-state products, and register-resident feedback on AMX. The locally tuned GPU-flow CPU port is the core baseline. Both core arms now use the *same* efficient short convolution. Short convolution is required model computation and a CPU implementation obligation, not a separate paper contribution. The active manuscript no longer presents its optimization or standalone speedup as a contribution.

The trained convolution weights remain FP32, with BF16 activations and FP32 accumulation through AVX-512. Both examined checkpoints use a four-tap window. A3B invokes one packed QKV convolution per KDA layer; the Kimi-K3 dense layer replay invokes Q, K, and V separately. A3B's real decode state is interleaved `[slots,C,3]`; the final v5 path handles that layout and passed 258 semantic cases. These implementation details and historical operator timings are retained only in [the engineering record](short_conv_engineering.md).

## Seven metrics after making convolution common

All ratios are paired reference A/B mean time divided by final AMX core time. The A3B primary column uses five workloads with all three model loads passing actual-forward geometry and reference-output controls (15/18 case/load cells). Its kernel and layer clocks are cumulative across the cohort; E2E phase clocks are median request intervals. K3 is a trained single-layer replay, not serving.

| Metric | A3B, 5 complete workloads | K3 dense layer replay |
|---|---:|---:|
| prefill-kernel | 1.9918× | 3.166× |
| prefill-KDA-layer | 1.0428× | 1.037× |
| e2e-prefill | 1.0278× | N/A |
| decode-kernel | 1.2175× | 1.164× |
| decode-KDA-layer | 1.0390× | 1.003× |
| e2e-decode | 1.0464× | N/A |
| e2e-total | 1.0348× | N/A |

The five complete A3B workloads are S_B1, M_B1, L_B1, M_B4_equal, and M_B4_ragged. B8 has two model loads with different reference A/B decode-forward schedules, including 128- and 254-forward paths. We therefore do not report a six-workload complete-matrix geometric mean. Descriptive as-served E2E ratios across all six workloads are 1.0796× prefill, 1.0205× decode, and 1.0358× total; these include scheduler changes.

Each of the 54 timed A3B arm/case/load cohorts received a same-shape eight-token warmup. Baseline A/B generated IDs agree for 57/57 requests; final AMX core and baseline A match complete generated sequences for 24/57. Candidate output paths can affect serving clocks, so E2E ratios are observed system outcomes rather than solely core-attributable gains. The pre-warmup `a3b_common_conv_v3` result, including its 1.117× prefill-layer ratio, is superseded because the first baseline arm had warmup bias. A post-analysis per-metric A/A ≤5% screen changes prefill-layer from 1.0428× to 1.0215× (11/15 cells), decode-kernel from 1.2175× to 1.1526× (12/15), and leaves e2e-total at 1.0348× (15/15). This sensitivity screen does not replace the balanced primary table.

In separate B4 instrumentation, the shared optimized convolution occupies 16.7%–19.2% of prefill-layer time and the KDA core 6.1%–8.0%. A core-only Amdahl substitution predicts 1.037–1.049× layer gain, consistent with the measured 1.043× scale. The decode core occupies 2.9%–3.1% of the layer, with a direct 1.004–1.006× Amdahl prediction; the measured decode-layer 1.039× also reflects surrounding execution effects. Further convolution work alone cannot turn a roughly 2× core result into a comparable full-layer gain.

K3's four layer cases each have three fresh Docker-process repetitions passing the prespecified 5% full-layer A/A gate and saved normalized-RMS oracle. Its one-token decode case uses the layer harness's prefill-style convolution; no K3 E2E claim follows from this replay.

All builds, correctness tests, profiles, and experiments ran in the `amx-a3b-bench` Docker container on the Xeon 6982P-C AMX server. The A3B checkpoint revision is `e1df551a447157d4658b573f9a695d57658590e9`; K3 is `f831ab66814297da540d832a5235f8e904f29d06`. The campaign used 64 workers without host CPU isolation. Source and full raw logs remain in `amx-auto-research/research/kda_system/short_conv_support_20261127/` and `amx-auto-research/reports/kda_system/short_conv_support_20261127/`.

## Attached evidence

| File | Contents |
|---|---|
| [working_draft_icml2026_common_baseline.pdf](working_draft_icml2026_common_baseline.pdf) | 25-page working paper, SHA-256 `aa30f2437790c18ee221bc2f075ec1bb84f048b99aa9ff276430226b71b8afe5`. |
| [a3b_common_conv_warm_v4_summary.md](a3b_common_conv_warm_v4_summary.md), [a3b_common_conv_warm_v4_seven_metrics.json](a3b_common_conv_warm_v4_seven_metrics.json) | Per-workload seven metrics, A/A sensitivity, as-served E2E, output and geometry controls, B4 instrumentation. |
| [k3_common_conv_layer_summary.md](k3_common_conv_layer_summary.md), [k3_common_conv_layer_summary.json](k3_common_conv_layer_summary.json) | Three-process layer replay and oracle status. |
| [a3b_plan.json](a3b_plan.json), [a3b_manifest.json](a3b_manifest.json), [a3b_control.json](a3b_control.json) | Frozen campaign plan, source/binary hashes, and execution controls. |
| [paper_receipt.json](paper_receipt.json), [archive_paper_receipt.json](archive_paper_receipt.json) | Manuscript source hashes and archived superseded convolution report. |
| [short_conv_engineering.md](short_conv_engineering.md) | CPU implementation, semantic tests, tuning history, and attribution boundaries; engineering material only. |

Earlier complete-call prefill results (2.11× geometric mean over five retained shapes) and the core ablation remain in [the previous update](../20261127_kda_amx_progress/README.md). The current paper uses the common-convolution replay for layer and E2E propagation.
