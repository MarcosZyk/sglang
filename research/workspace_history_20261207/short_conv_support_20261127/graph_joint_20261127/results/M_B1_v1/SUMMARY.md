# A3B KDA graph four-arm diagnostic: M_B1

One Docker model process, three bracketed temporal repetitions, layer 1. All arms use the same direct W4 prefill and interleaved v5 decode convolution, projections and MoE. The gate-only arm keeps the original recurrence; the core-only arm keeps the original gate preparation. The joint arm combines both. Timers are instrumented and do not replace a fresh-process, unprofiled seven-metric serving result.

Gate output and beta were byte-identical in 640 warmup calls. Gate-only generated sequences equal reference A/B in 3/3 repetitions; joint sequences equal core-only in 3/3. Joint matches full baseline sequences in 0/3 repetitions.

## Seven diagnostic metrics

| Metric | Reference ms | Joint ms | Paired GM | Range |
|---|---:|---:|---:|---:|
| prefill-kernel | 3.911 | 2.650 | 1.476× | 1.400–1.555× |
| prefill-KDA-layer | 82.409 | 61.603 | 1.307× | 1.196–1.369× |
| e2e-prefill | 1482.845 | 1818.645 | 0.818× | 0.806–0.834× |
| decode-kernel | 6.201 | 5.943 | 1.043× | 0.987–1.096× |
| decode-KDA-layer | 202.523 | 216.871 | 0.932× | 0.898–0.960× |
| e2e-decode | 5750.054 | 9218.398 | 0.622× | 0.618–0.626× |
| e2e-total | 7234.001 | 11030.748 | 0.654× | 0.649–0.658× |

## Prefill backend graph

| Stage | Reference ms | Gate only ms | Core only ms | Joint ms | Joint paired GM |
|---|---:|---:|---:|---:|---:|
| short_conv | 12.105 | 11.593 | 12.446 | 12.528 | 1.020× |
| gate_beta_prepare | 8.223 | 2.472 | 8.053 | 2.678 | 1.972× |
| recurrence_core | 3.911 | 4.574 | 2.196 | 2.650 | 1.476× |
| backend_residual | 4.342 | 0.242 | 4.563 | 0.236 | 18.679× |
| backend_graph | 29.032 | 18.734 | 27.258 | 18.105 | 1.434× |
- reference_to_gate_only: graph 1.540×, range 1.493–1.602×.
- reference_to_core_only: graph 1.052×, range 1.018–1.075×.
- reference_to_joint: graph 1.434×, range 1.062–1.676×.
- gate_only_to_joint: graph 0.932×, range 0.711–1.098×.
- core_only_to_joint: graph 1.363×, range 0.997–1.629×.

## Decode backend graph

| Stage | Reference ms | Gate only ms | Core only ms | Joint ms | Joint paired GM |
|---|---:|---:|---:|---:|---:|
| short_conv | 11.282 | 11.857 | 11.258 | 12.049 | 0.926× |
| gate_beta_prepare | 12.174 | 13.687 | 12.278 | 13.887 | 0.864× |
| recurrence_core | 6.201 | 6.458 | 5.499 | 5.943 | 1.043× |
| backend_residual | 12.197 | 12.701 | 12.233 | 13.162 | 0.929× |
| backend_graph | 41.748 | 44.860 | 41.277 | 45.041 | 0.923× |
- reference_to_gate_only: graph 0.938×, range 0.931–0.945×.
- reference_to_core_only: graph 1.018×, range 1.004–1.041×.
- reference_to_joint: graph 0.923×, range 0.892–0.945×.
- gate_only_to_joint: graph 0.984×, range 0.958–1.000×.
- core_only_to_joint: graph 0.907×, range 0.888–0.925×.

## Limits

A/B variation, generated token paths and adjacent layer work must be checked before attributing complete-layer or E2E changes. A graph speedup is an observed sum at the RadixLinearAttention boundary; it does not by itself prove a new AMX-specific fusion. Raw data and hashes are in analysis.json and the cohort/profile/geometry records.
