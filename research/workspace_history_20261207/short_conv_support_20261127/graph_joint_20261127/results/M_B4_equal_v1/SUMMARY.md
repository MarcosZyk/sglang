# A3B KDA graph four-arm diagnostic: M_B4_equal

One Docker model process, three bracketed temporal repetitions, layer 1. All arms use the same direct W4 prefill and interleaved v5 decode convolution, projections and MoE. The gate-only arm keeps the original recurrence; the core-only arm keeps the original gate preparation. The joint arm combines both. Timers are instrumented and do not replace a fresh-process, unprofiled seven-metric serving result.

Gate output and beta were byte-identical in 680 warmup calls. Gate-only generated sequences equal reference A/B in 3/3 repetitions; joint sequences equal core-only in 3/3. Joint matches full baseline sequences in 0/3 repetitions.

## Seven diagnostic metrics

| Metric | Reference ms | Joint ms | Paired GM | Range |
|---|---:|---:|---:|---:|
| prefill-kernel | 16.584 | 7.893 | 2.077× | 1.912–2.229× |
| prefill-KDA-layer | 265.114 | 229.458 | 1.175× | 1.143–1.219× |
| e2e-prefill | 5746.862 | 5174.407 | 1.151× | 1.047–1.238× |
| decode-kernel | 10.013 | 8.415 | 1.196× | 1.145–1.238× |
| decode-KDA-layer | 348.159 | 322.440 | 1.072× | 1.052–1.092× |
| e2e-decode | 10065.002 | 8705.120 | 1.142× | 1.101–1.195× |
| e2e-total | 15834.316 | 13785.716 | 1.145× | 1.139–1.149× |

## Prefill backend graph

| Stage | Reference ms | Gate only ms | Core only ms | Joint ms | Joint paired GM |
|---|---:|---:|---:|---:|---:|
| short_conv | 45.602 | 45.992 | 46.087 | 45.990 | 0.989× |
| gate_beta_prepare | 38.471 | 6.466 | 40.009 | 6.664 | 5.555× |
| recurrence_core | 16.584 | 17.355 | 7.435 | 7.893 | 2.077× |
| backend_residual | 14.573 | 10.896 | 14.714 | 12.211 | 1.251× |
| backend_graph | 115.606 | 80.705 | 108.585 | 74.250 | 1.585× |
- reference_to_gate_only: graph 1.422×, range 1.322–1.486×.
- reference_to_core_only: graph 1.052×, range 1.011–1.088×.
- reference_to_joint: graph 1.585×, range 1.520–1.662×.
- gate_only_to_joint: graph 1.114×, range 1.076–1.150×.
- core_only_to_joint: graph 1.506×, range 1.434–1.644×.

## Decode backend graph

| Stage | Reference ms | Gate only ms | Core only ms | Joint ms | Joint paired GM |
|---|---:|---:|---:|---:|---:|
| short_conv | 21.317 | 21.234 | 22.421 | 23.231 | 0.899× |
| gate_beta_prepare | 17.175 | 17.671 | 16.758 | 17.834 | 0.966× |
| recurrence_core | 10.013 | 9.682 | 8.492 | 8.415 | 1.196× |
| backend_residual | 12.765 | 12.700 | 12.568 | 12.886 | 0.996× |
| backend_graph | 61.653 | 60.962 | 60.197 | 62.259 | 0.978× |
- reference_to_gate_only: graph 1.000×, range 0.986–1.021×.
- reference_to_core_only: graph 1.018×, range 1.012–1.024×.
- reference_to_joint: graph 0.978×, range 0.966–0.994×.
- gate_only_to_joint: graph 0.978×, range 0.946–1.009×.
- core_only_to_joint: graph 0.961×, range 0.955–0.971×.

## Limits

A/B variation, generated token paths and adjacent layer work must be checked before attributing complete-layer or E2E changes. A graph speedup is an observed sum at the RadixLinearAttention boundary; it does not by itself prove a new AMX-specific fusion. Raw data and hashes are in analysis.json and the cohort/profile/geometry records.
