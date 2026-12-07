# AMX KDA cache tuning: verified results

Final selected implementation: C32, eight-register value row, coefficient-vector reuse, direct incoming BF16 production. Default padding and compiler barriers remain disabled.

At64 balanced cores the primary GPU-dataflow CPU port comparison is **2.373x geometric mean**. Relative to the preserved AMX C64 implementation, this round adds **1.173x**; the latter is a diagnostic incremental comparison.

Ratios are the median of three same-process ratios; raw latency is the median of three process medians. Their quotients can differ. Every selected control passed the5% gate. No historical ratios are multiplied.

| ServeGen geometry | GPU-dataflow CPU port ms | Existing AMX C64 ms | Tuned C64 ms | Selected C32 ms | GPU port / selected | Existing / selected |
|---|---:|---:|---:|---:|---:|---:|
| S_B1 [326] | 2.391 | 1.010 | 0.907 | 0.788 | 3.056x | 1.297x |
| M_B1 [1286] | 5.280 | 2.580 | 2.379 | 2.072 | 2.536x | 1.266x |
| L_B1 [6843] | 29.717 | 18.858 | 18.662 | 17.555 | 1.687x | 1.074x |
| M_B4_equal [1286, 1286, 1286, 1286] | 23.387 | 11.430 | 9.900 | 9.898 | 2.363x | 1.135x |
| M_B4_ragged [326, 624, 1286, 2908] | 25.027 | 11.511 | 10.093 | 10.364 | 2.435x | 1.107x |

The fixed-C64 tuned arm reaches 2.217x geometric mean versus the same reference. At C32 the source-copy control isolates added cache/SIMD tuning from chunk selection.

## What changed and why

1. Keep the current triangular-solve value row in eight ZMM registers throughout its ordered feedback loop, then store once. At C64 this removes1.97 MiB of source-level local current-row load/store traffic per head/chunk.
2. Reuse query/key vectors while producing causal coefficients; mathematical reduction order is preserved.
3. Emit incoming weighted key/query BF16 rows directly. Removing FP32 r[2*C,128] saves64 KiB scratch and128 KiB logical write/read traffic at C64 (half at C32). FP32 normalization and coefficients remain.
4. Fix one global C32 configuration. The per-token model a/C+b+c*C balances repeated state preparation against token-pair work. Hold-out geometries and32/48/64/80/96-core budgets verify the fixed choice.

## L1/L2 conclusions

Measured L1D is48 KiB,64 sets,12 ways,64-byte lines; L2 is2 MiB/core. Full owner state/workspace is an L2-level concern; the currently reused correction panel and other streams determine L1 behavior.
A128-float Delta row steps8 lines, so a fixed fragment visits8 of64 L1 sets. At C128 the16 resident lines per visited set exceed12 ways. Padding to144 floats steps9 lines and distributes row starts over all64 sets.
The following SAME-BACKING-POINTER phase experiment keeps all inputs and the per-head scratch base address fixed. All layouts/panels are bitwise equal. Allocation and coefficient preparation are outside timing; times are triangular solve only, amortized over64 repetitions per call.

| Chunk | Value panel | Dense solve ms | Padded solve ms | Dense/padded median | Process ratio range |
|---:|---:|---:|---:|---:|---:|
| 32 | 32 | 0.004819 | 0.004681 | 1.029x | 0.999–1.030x |
| 32 | 64 | 0.004450 | 0.004870 | 0.895x | 0.889–0.940x |
| 32 | 128 | 0.004099 | 0.004153 | 0.988x | 0.987–1.000x |
| 64 | 32 | 0.011131 | 0.011014 | 1.005x | 1.001–1.028x |
| 64 | 64 | 0.009356 | 0.010722 | 0.897x | 0.835–0.912x |
| 64 | 128 | 0.008944 | 0.008994 | 1.006x | 0.993–1.019x |
| 128 | 32 | 0.035138 | 0.034308 | 1.031x | 1.024–1.038x |
| 128 | 64 | 0.029690 | 0.027204 | 1.088x | 1.081–1.093x |
| 128 | 128 | 0.029377 | 0.029324 | 1.003x | 1.000–1.013x |

Padding helps the C128/R64 regime but has no consistent selected-C32 gain. Smaller panels expose only2/4 independent vector FMA chains versus8 at R128 and usually lose throughput. Capacity, set mapping, and independent accumulation must be considered together. The C128 phase intervention supports a layout-sensitive cause; PMU cache-miss events were denied and no cache-miss count is claimed.

## Shared runtime behavior

Output initialization remains identical in all primary arms. The separate long-input diagnostic found empty output allocation far slower than zero-init/page pre-touch, accompanied by many more minor faults and high worker CPU time. Several head owners write different fragments of a shared token-major4 KiB page. This behavior prevents treating omitted zero-init as a valid kernel optimization. It is shared execution support.

## Validation and reproducibility

- 208 same-chunk numerical arm checks,72 same-pointer layout checks,6 independent FP64 phase checks, and10 integration/API checks, including actual SGLang extend/decode calls, passed.
- 13 distinct operator geometry/core cells, three accepted fresh-process observations each. Raw campaigns retain the rejected GPU control and its complete repeated cohort.
- Current source/binary are unchanged. The new selected wrapper and explicit new-process SGLang installer reside beside the tuning sources; existing serving containers were not patched.
- All timing campaigns used the shared pipeline lock, balanced physical-domain binding, cleared LD_PRELOAD, and verified standby-container restoration. Host CPU/kernel settings were not changed.
- Workload lengths/batch geometry come from ServeGen; numerical operands are trained A3B layer0 captures, repeated modulo4096 when necessary. These are operator results.

Artifacts: AGGREGATE.json, complete_operator.csv, stride_phase.csv; raw paired/, paired_confirm/, layout_phase/, screen*/ and padding_confirm/ directories. CACHE_MODEL.md explains the restricted design model.
