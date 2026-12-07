# A3B KDA decoder layer 1: unified operator profile

Normal optimized-core path, shadow disabled. Six measured requests per cohort after two shape warmups. Decode values are per forward: average over 31 decode forwards within a request, then median over six requests. Brackets are the min/max of the six request-level values. Percentages use summed wall times over the same measured forwards, so independently reported medians need not add exactly.

All five cohorts used the same model revision and a 64-worker CPU affinity configuration (the runner verified its own affinity; worker placement was not separately probed). No radix cache, no speculative path, no CPU graph. B4 prefill was actually split into 4096-token and 1048-token forwards. Model outputs were stable across repetitions. Host cores were not isolated from other workloads, so the bracketed spread matters. These are instrumented diagnostic clocks, not an unprofiled seven-metric speedup campaign.

## Whole decoder layer

| Execution shape | Layer total ms | KDA attention ms (% layer) | Unified op ms (% layer) | MoE ms (% layer) | Recurrence ms (% layer) |
|---|---:|---:|---:|---:|---:|
| B1 prefill, 1286 tokens | 72.27 [71.46, 74.05] | 47.08 (65.4%) | 42.23 (58.6%) | 24.72 (34.2%) | 2.65 (3.6%) |
| B4 prefill chunk 1, 4096 tokens | 294.00 [271.22, 314.38] | 226.19 (77.0%) | 164.97 (56.2%) | 66.57 (22.8%) | 8.03 (2.7%) |
| B4 prefill chunk 2, 1048 tokens | 60.18 [55.65, 72.83] | 38.83 (65.8%) | 34.78 (58.9%) | 20.68 (33.7%) | 2.31 (3.8%) |
| B1 decode, 1 token/request | 1.67 [1.64, 1.78] | 0.82 (48.4%) | 0.29 (16.9%) | 0.72 (43.6%) | 0.04 (2.6%) |
| B4 decode, 1 token/request | 2.60 [2.56, 2.66] | 1.45 (56.1%) | 0.62 (24.1%) | 0.98 (37.6%) | 0.06 (2.4%) |

## Main observations

- B1 prefill: recurrence 2.65 (3.6%) of the full decoder layer; gated RMSNorm 17.96 (25.0%), short convolution 8.43 (11.7%), and MoE 24.72 (34.2%).
- First B4 prefill chunk: input projection 46.18 (15.7%), gated RMSNorm 84.35 (29.6%), short convolution 42.35 (14.4%), and recurrence 8.03 (2.7%).
- B4 decode: layer 2.60 ms, including MoE 0.98 (37.6%), input projection 0.51 (19.6%), short convolution 0.35 (13.4%), and recurrence 0.06 (2.4%).
- The residual outside named C++ phases includes operator entry/return and temporary tensor cleanup. The separate attention residual includes Python wrapper work and temporary release; these clocks do not isolate allocator or dispatcher costs.

## Disjoint layer breakdown

| Component | B1 prefill 1286 ms (% layer) | B4 prefill 4096 ms (% layer) | B4 prefill 1048 ms (% layer) | B1 decode ms (% layer) | B4 decode ms (% layer) |
|---|---:|---:|---:|---:|---:|
| Attention boundary prepare | 0.09 (0.1%) | 0.22 (0.1%) | 0.10 (0.2%) | 0.04 (2.3%) | 0.05 (2.0%) |
| Input projection | 3.29 (4.6%) | 46.18 (15.7%) | 2.44 (4.0%) | 0.31 (18.2%) | 0.51 (19.6%) |
| Sequence metadata | 0.11 (0.2%) | 0.22 (0.1%) | 0.13 (0.2%) | 0.09 (5.3%) | 0.09 (3.5%) |
| C++ weight/setup | 0.01 (0.0%) | 0.01 (0.0%) | 0.01 (0.0%) | 0.00 (0.1%) | 0.00 (0.1%) |
| Short convolution | 8.43 (11.7%) | 42.35 (14.4%) | 6.91 (14.2%) | 0.12 (7.2%) | 0.35 (13.4%) |
| Gate and beta | 7.90 (10.9%) | 16.14 (5.4%) | 3.22 (5.6%) | 0.04 (2.6%) | 0.08 (3.3%) |
| KDA recurrence | 2.65 (3.6%) | 8.03 (2.7%) | 2.31 (3.8%) | 0.04 (2.6%) | 0.06 (2.4%) |
| Gated RMSNorm | 17.96 (25.0%) | 84.35 (29.6%) | 17.42 (28.2%) | 0.06 (3.3%) | 0.11 (4.1%) |
| Operator entry/return and temporary cleanup (unattributed) | 5.33 (7.4%) | 11.67 (4.1%) | 4.36 (7.1%) | 0.02 (1.1%) | 0.02 (0.9%) |
| Output projection | 1.39 (1.9%) | 2.33 (0.8%) | 1.42 (2.6%) | 0.09 (5.5%) | 0.18 (7.0%) |
| Other attention path (unattributed) | 0.06 (0.1%) | 12.25 (4.2%) | 0.08 (0.1%) | 0.04 (2.1%) | 0.04 (1.6%) |
| Attention boundary finish | 0.03 (0.0%) | 0.05 (0.0%) | 0.04 (0.1%) | 0.01 (0.8%) | 0.01 (0.5%) |
| FFN boundary prepare | 0.10 (0.1%) | 0.23 (0.1%) | 0.11 (0.2%) | 0.04 (2.4%) | 0.05 (2.1%) |
| MoE/FFN | 24.72 (34.2%) | 66.57 (22.8%) | 20.68 (33.7%) | 0.72 (43.6%) | 0.98 (37.6%) |
| FFN boundary finish | 0.07 (0.1%) | 0.11 (0.0%) | 0.08 (0.1%) | 0.04 (2.4%) | 0.04 (1.6%) |
| Other layer wrapper | 0.00 (0.0%) | 0.01 (0.0%) | 0.01 (0.0%) | 0.00 (0.2%) | 0.00 (0.1%) |

## Inside the unified C++ operator

| Component | B1 prefill 1286 ms (% op) | B4 prefill 4096 ms (% op) | B4 prefill 1048 ms (% op) | B1 decode ms (% op) | B4 decode ms (% op) |
|---|---:|---:|---:|---:|---:|
| Weight/setup | 0.01 (0.0%) | 0.01 (0.0%) | 0.01 (0.0%) | 0.00 (0.8%) | 0.00 (0.4%) |
| Short convolution | 8.43 (19.9%) | 42.35 (25.7%) | 6.91 (24.1%) | 0.12 (42.6%) | 0.35 (55.6%) |
| Gate and beta | 7.90 (18.6%) | 16.14 (9.7%) | 3.22 (9.6%) | 0.04 (15.4%) | 0.08 (13.5%) |
| KDA recurrence | 2.65 (6.1%) | 8.03 (4.8%) | 2.31 (6.4%) | 0.04 (15.3%) | 0.06 (9.9%) |
| Gated RMSNorm | 17.96 (42.7%) | 84.35 (52.6%) | 17.42 (47.8%) | 0.06 (19.3%) | 0.11 (17.0%) |
| Entry/return and temporary cleanup (unattributed) | 5.33 (12.6%) | 11.67 (7.2%) | 4.36 (12.0%) | 0.02 (6.6%) | 0.02 (3.6%) |

## MoE detail

| Component | B1 prefill 1286 ms (% MoE) | B4 prefill 4096 ms (% MoE) | B4 prefill 1048 ms (% MoE) | B1 decode ms (% MoE) | B4 decode ms (% MoE) |
|---|---:|---:|---:|---:|---:|
| Shared experts | 1.33 (5.5%) | 5.24 (7.8%) | 1.02 (4.9%) | 0.13 (18.2%) | 0.17 (17.1%) |
| Router projection | 0.13 (0.5%) | 0.22 (0.3%) | 0.12 (0.6%) | 0.03 (4.9%) | 0.04 (4.5%) |
| Top-k routing | 0.14 (0.6%) | 0.23 (0.3%) | 0.14 (0.7%) | 0.05 (7.4%) | 0.07 (6.8%) |
| Routed experts | 22.92 (92.6%) | 59.12 (89.0%) | 18.99 (92.4%) | 0.42 (59.5%) | 0.62 (63.2%) |
| Other MoE work | 0.20 (0.9%) | 1.70 (2.6%) | 0.35 (1.5%) | 0.07 (10.1%) | 0.08 (8.4%) |

Timing boundaries: layer total is `KimiDecoderLayer.forward`; KDA attention is `KimiDeltaAttention.forward`; the unified op is one `torch.ops.kda_unified_cpu_v2.forward` call. C++ phase clocks measure internal stages, while the operator wall clock also contains PyTorch dispatch and return. The exact launch command, model revision, image digest, output hashes, raw traces and per-repetition values are retained in this result directory. Source hashes are in status.json; the source files are under research/kda_system/short_conv_support_20261127/unified_operator_20261128.
