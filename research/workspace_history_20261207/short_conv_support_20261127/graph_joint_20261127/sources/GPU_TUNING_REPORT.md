# Parameter-tuned GPU-flow baseline and AMX redesign

One frozen parameter-only configuration: C64_S64_O128_N64_P16.
151 distinct configurations were screened on two training geometries;14 shortlisted parameters were compared in three fresh processes before final confirmation.
No stage, algorithm, or intermediate was removed from the GPU-flow baseline. AMX redesign is measured directly against this stronger baseline.

| Geometry | Default port ms | Tuned port ms | AMX redesign ms | Default / tuned | Tuned / AMX |
|---|---:|---:|---:|---:|---:|
| S_B1 [326] | 2.186 | 2.082 | 0.753 | 1.076x | 2.765x |
| M_B1 [1286] | 4.954 | 4.652 | 2.116 | 1.065x | 2.186x |
| L_B1 [6843] | 28.680 | 26.206 | 18.462 | 1.086x | 1.430x |
| M_B4_equal [1286, 1286, 1286, 1286] | 22.018 | 20.587 | 9.781 | 1.072x | 2.105x |
| M_B4_ragged [326, 624, 1286, 2908] | 25.210 | 24.008 | 10.504 | 1.050x | 2.288x |

Five-case geometric means: default/tuned 1.070x; tuned/AMX 2.108x; default/AMX 2.252x.

Raw milliseconds are aggregated separately from same-process ratios; ratios need not equal quotients of displayed medians.

## Worker budgets

| Cores | Geometry | Default ms | Tuned ms | AMX ms | Tuned / AMX |
|---:|---|---:|---:|---:|---:|
| 32 | M_B1 | 7.580 | 6.944 | 1.975 | 3.526x |
| 32 | M_B4_ragged | 41.940 | 38.507 | 13.177 | 2.875x |
| 48 | M_B1 | 5.757 | 5.606 | 1.958 | 2.838x |
| 48 | M_B4_ragged | 31.249 | 29.886 | 11.510 | 2.597x |
| 64 | M_B1 | 4.954 | 4.652 | 2.116 | 2.186x |
| 64 | M_B4_ragged | 25.210 | 24.008 | 10.504 | 2.288x |
| 80 | M_B1 | 5.111 | 4.688 | 2.198 | 2.123x |
| 80 | M_B4_ragged | 23.351 | 23.454 | 10.824 | 2.126x |
| 96 | M_B1 | 5.097 | 4.881 | 2.331 | 2.094x |
| 96 | M_B4_ragged | 21.441 | 20.550 | 11.240 | 1.871x |

## Controls and provenance

The study has13 geometry/core cells and39 accepted process observations. Of42 attempted observations, the original96-core unequal-B4 three-process cohort was excluded in full after rep0 failed the frozen5% A/A rule. A new three-process cohort passed for all three arms; the original raw records remain preserved.
All other ordinary fixes and CPU ISA support are shared. State reset and warmups lie outside clocks; fresh zeroed output allocation, normalization, exponentiation, coefficients, inverse/direct solve, matrix products, packing, readout and state update lie inside.
The parameter-only source defaults match the frozen port bitwise.171 numerical/API checks,17 padding/source-copy checks, and8 real SGLang frontend checks pass. Padding0/16 preserves the computed output and state bitwise.
The baseline's chunk64, state-tile64, output-tile128, dot-N64 and inverse scratch padding16 are fixed for every final geometry and core budget. Our existing AMX C32/variant13 is unchanged.
The baseline retains the full inverse, U/Z, global coefficients/corrections/end-key tables, per-chunk incoming memory snapshots, independent state/readout grids and the original small-grid branching rule. Tuning changes their granularity, cache footprint and local address layout.
Timing receipts cover Docker/image identity, source/binary hashes, physical-domain-balanced worker affinity, A/A ordering, and standby restoration. These are numerical-operator CPU comparisons; full-model inference and GPU-device comparisons have separate boundaries.
The search establishes the strongest eligible measured configuration in the declared finite parameter envelope. It does not prove unrestricted optimality of every possible implementation of the GPU graph.
