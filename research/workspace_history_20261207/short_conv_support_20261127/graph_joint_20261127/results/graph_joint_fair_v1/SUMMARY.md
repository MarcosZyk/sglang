# A3B fair KDA graph campaign (two existing workloads)

The main comparison holds optimized W4 convolution and a diagnostic-selected gate policy equal: M_B1 uses original preparation, M_B4_equal uses owned-storage prefill preparation, and all decode uses original preparation. Reference A/B use the parameter-tuned GPU-flow CPU port; the candidate changes only the recurrence core. Alternate-gate arms are engineering ablations.

Three independent Docker model loads; each case has reference A/candidate/reference B with shape warmups. Absolute times are cross-process medians; speedups are paired within process, then geometric means. This is a two-case subset, not the full five-workload matrix.

## M_B1

Selected common gate policy: original gate.
Geometry-matched processes: 3/3. Same-core generated sequences match in all accepted cells; AMX/core candidate matches baseline generated requests in 0/3.

| Metric | GPU-flow CPU port ms | AMX core ms | Paired GM | Process range | A/B relative range |
|---|---:|---:|---:|---:|---:|
| prefill-kernel | 4.487 | 2.322 | 1.782× | 1.562–1.933× | 8.2–25.8% |
| prefill-KDA-layer | 57.817 | 55.260 | 1.048× | 1.045–1.053× | 4.0–15.2% |
| e2e-prefill | 1414.012 | 1370.045 | 1.031× | 1.029–1.033× | 1.6–5.5% |
| decode-kernel | 6.396 | 5.675 | 1.048× | 0.939–1.133× | 0.1–5.0% |
| decode-KDA-layer | 206.930 | 206.482 | 0.984× | 0.944–1.007× | 0.7–3.8% |
| e2e-decode | 9134.600 | 9418.976 | 0.991× | 0.970–1.005× | 0.4–2.2% |
| e2e-total | 10545.788 | 10789.022 | 0.997× | 0.977–1.008× | 0.1–2.9% |

Supplemental model forward: prefill 1.031× and decode 0.989×; these exclude scheduler/HTTP and are cumulative forward clocks.
Alternate gate → selected gate, same GPU-flow core: prefill-layer 0.800×; e2e-prefill 0.858×.
Alternate-gate port → alternate-gate AMX core: prefill-kernel 1.729×, prefill-layer 1.062×.

## M_B4_equal

Selected common gate policy: owned prefill gate.
Geometry-matched processes: 3/3. Same-core generated sequences match in all accepted cells; AMX/core candidate matches baseline generated requests in 6/12.

| Metric | GPU-flow CPU port ms | AMX core ms | Paired GM | Process range | A/B relative range |
|---|---:|---:|---:|---:|---:|
| prefill-kernel | 18.753 | 7.747 | 2.224× | 1.969–2.566× | 5.7–12.2% |
| prefill-KDA-layer | 251.741 | 228.085 | 1.040× | 1.004–1.116× | 0.3–10.7% |
| e2e-prefill | 5258.081 | 5350.649 | 1.013× | 0.983–1.034× | 0.1–12.3% |
| decode-kernel | 10.292 | 8.742 | 1.195× | 1.168–1.216× | 0.6–3.7% |
| decode-KDA-layer | 348.479 | 326.797 | 1.079× | 1.051–1.115× | 1.1–3.0% |
| e2e-decode | 10314.092 | 9270.913 | 1.094× | 1.069–1.113× | 0.1–4.3% |
| e2e-total | 15294.647 | 14542.394 | 1.067× | 1.052–1.086× | 0.1–0.5% |

Supplemental model forward: prefill 1.032× and decode 1.095×; these exclude scheduler/HTTP and are cumulative forward clocks.
Alternate gate → selected gate, same GPU-flow core: prefill-layer 1.129×; e2e-prefill 1.137×.
Alternate-gate port → alternate-gate AMX core: prefill-kernel 2.189×, prefill-layer 1.034×.

## Interpretation

The gate materialization policy is common baseline engineering. The primary comparison isolates the recurrence design under the same selected gate policy. Generated-token differences across recurrence cores can change later MoE and E2E paths, so layer/E2E contrasts are observations rather than a pure core attribution. No GPU-device timing was performed; CPU proportions cannot establish equality to a GPU layer distribution.
