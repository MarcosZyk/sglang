# A3B KDA layer 1 profile with the common final short convolution

Workload: M_B4_equal (4 × 1,286 input tokens, 128 generated tokens/request). The tuned GPU-flow CPU port and final AMX KDA core share direct FP32-weight W4 prefill convolution and interleaved-state v5 decode convolution. One Docker server ran three alternating A/core/B repetitions after generic and same-shape warmups. This is an opt-in wall-clock diagnosis; use the unprofiled v4 campaign for headline speedups.

Geometry-matched repetitions: [0, 1, 2]/3. Baseline A/B generated sequences: 12/12 requests identical. Candidate matched complete baseline sequences in 0/3 four-request repetitions, or 6/12 individual requests.

## Findings

Prefill uses 2 model forwards because 5,144 offered tokens exceed the 4,096-token prefill cap. The baseline layer spends 15.7% in the common short convolution and 6.0% in the recurrence core. Replacing only the core predicts 1.028× layer speedup; the instrumented paired observation is 1.017×. The 0.8%–3.9% baseline A/B layer separation limits precision.

Decode spans 127 forwards. The baseline layer spends 6.0% in convolution, 2.9% in core, and 46.2% in MoE. The observed layer saving is 32.15 ms; routed experts account for a 30.07 ms clock difference, while the core saves 1.47 ms. The core-only Amdahl prediction is 1.004×, versus 1.098× instrumented layer ratio. Candidate generated sequences differ, so the MoE clock difference is an observed surrounding-path effect, not a core-only gain.

The unprofiled v4 M_B4_equal cohort records 1.028× prefill-layer and 1.089× decode-layer. Those are the latency results to quote; stage clocks here explain composition and are subject to instrumentation overhead.

## Prefill

Layer 1 cumulative time: baseline 327.79 ms, final core 322.28 ms; instrumented paired GM 1.017×. Core-only Amdahl prediction 1.028×. Forward calls per cohort: 2. Time is cumulative over those calls.

| Disjoint stage | Baseline ms | Baseline share | Final ms | Final share |
|---|---:|---:|---:|---:|
| Attention boundary prepare / input norm | 0.38 | 0.1% | 0.33 | 0.1% |
| QKV, beta, forget/output-gate input projection | 67.90 | 20.7% | 66.06 | 20.5% |
| Short convolution (FP32 W4) | 51.43 | 15.7% | 51.15 | 15.9% |
| KDA recurrence input preparation | 41.18 | 12.6% | 44.29 | 13.7% |
| KDA recurrence core | 19.68 | 6.0% | 10.90 | 3.4% |
| Radix attention other (state/output glue) | 11.18 | 3.4% | 12.08 | 3.7% |
| KDA output norm and gate | 6.72 | 2.1% | 9.61 | 3.0% |
| KDA output projection | 3.49 | 1.1% | 3.94 | 1.2% |
| Other KDA attention | 17.91 | 5.5% | 17.74 | 5.5% |
| Attention boundary finish / residual | 0.10 | 0.0% | 0.11 | 0.0% |
| FFN boundary prepare / norm | 0.36 | 0.1% | 0.36 | 0.1% |
| MoE shared experts | 20.35 | 6.2% | 20.87 | 6.5% |
| MoE router projection | 0.34 | 0.1% | 0.36 | 0.1% |
| MoE top-k | 0.41 | 0.1% | 0.42 | 0.1% |
| MoE routed experts | 82.21 | 25.1% | 81.67 | 25.3% |
| MoE other / combine | 3.90 | 1.2% | 2.10 | 0.7% |
| FFN boundary finish / residual | 0.19 | 0.1% | 0.20 | 0.1% |
| Other layer overhead | 0.08 | 0.0% | 0.08 | 0.0% |
| **Layer 1 total** | **327.79** | **100%** | **322.28** | **100%** |

Baseline A/B layer-clock separation across accepted repetitions: 0.8%–3.9%.

## Decode

Layer 1 cumulative time: baseline 360.47 ms, final core 328.32 ms; instrumented paired GM 1.098×. Core-only Amdahl prediction 1.004×. Forward calls per cohort: 127. Time is cumulative over those calls.

| Disjoint stage | Baseline ms | Baseline share | Final ms | Final share |
|---|---:|---:|---:|---:|
| Attention boundary prepare / input norm | 6.40 | 1.8% | 6.48 | 2.0% |
| QKV, beta, forget/output-gate input projection | 64.40 | 17.9% | 63.02 | 19.2% |
| Short convolution (FP32 W4) | 21.72 | 6.0% | 22.45 | 6.8% |
| KDA recurrence input preparation | 17.57 | 4.9% | 17.22 | 5.2% |
| KDA recurrence core | 10.48 | 2.9% | 9.01 | 2.7% |
| Radix attention other (state/output glue) | 13.86 | 3.8% | 13.85 | 4.2% |
| KDA output norm and gate | 15.85 | 4.4% | 15.85 | 4.8% |
| KDA output projection | 21.13 | 5.9% | 24.45 | 7.4% |
| Other KDA attention | 6.33 | 1.8% | 6.31 | 1.9% |
| Attention boundary finish / residual | 1.61 | 0.4% | 1.54 | 0.5% |
| FFN boundary prepare / norm | 6.77 | 1.9% | 6.54 | 2.0% |
| MoE shared experts | 23.17 | 6.4% | 22.26 | 6.8% |
| MoE router projection | 6.01 | 1.7% | 5.43 | 1.7% |
| MoE top-k | 7.68 | 2.1% | 7.53 | 2.3% |
| MoE routed experts | 121.61 | 33.7% | 91.54 | 27.9% |
| MoE other / combine | 8.04 | 2.2% | 7.62 | 2.3% |
| FFN boundary finish / residual | 5.75 | 1.6% | 5.24 | 1.6% |
| Other layer overhead | 2.08 | 0.6% | 1.99 | 0.6% |
| **Layer 1 total** | **360.47** | **100%** | **328.32** | **100%** |

Baseline A/B layer-clock separation across accepted repetitions: 1.0%–2.1%.

## Interpretation limits

- Each line is exclusive within the layer: nested timers are flattened by subtraction. Residual categories include Python timing overhead and unwrapped operations.
- Baseline and final core use the same convolution; its measured time is a shared layer cost, not a KDA-core gain.
- Instrumentation changes wall time. The formal A3B seven metrics remain those of the unprofiled a3b_common_conv_warm_v4 campaign.
- Decode is a complete 128-token serving replay using real interleaved [slots,C,3] state; it is distinct from the K3 single-token layer replay.

Raw evidence: profile.jsonl, geometry.jsonl, analysis.json, breakdown.csv, profile_manifest.json, status.json.
