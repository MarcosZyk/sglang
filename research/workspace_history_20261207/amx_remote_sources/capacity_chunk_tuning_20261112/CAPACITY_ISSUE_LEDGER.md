# Capacity tuning: corrected assumptions and validated support control

This ledger covers the complete KDA prefill parameter experiment in reports/kda_system/capacity_chunk_tuning_20261112.

| Earlier assumption | Correction and evidence | Classification |
|---|---|---|
| A small fixed chunk grid adequately explores CPU capacity | Derive chunk lengths from actual sequence length, head count and32/48/64/80/96 workers; test65 derived candidates across9 cells, confirm17 contrasts in51 accepted observations | Parameter-study coverage |
| Chunk×head jobs alone describe the operator's parallelism | Preparation/readout jobs vary with chunks, while state jobs are batch×head×value tiles; each state job traverses the request causally | Execution-model correction |
| Jobs close to cores imply that all cores receive work | Installed ATen/OpenMP gives ceil(J/P) consecutive jobs per worker. J96/P80 executes48 workers; J96/P96 executes96 | Runtime-capacity model |
| Fewer chunks automatically improve prefill | Length1286/H32/P64 C64→C656 cuts preparation jobs672→64 and snapshots42→4MiB, but full-inverse block-dot calls grow10752→787200; complete latency4.844→12.624ms | Algorithm/capacity tradeoff |
| Low head count can be handled by changing C | H8 chunk-only task matching has no stable gain. KeepingC64 and changing state value tile64→16 increases state jobs16→64, giving1.144× | Hardware-derived state tuning |
| The long-C3424 slowdown is solely inverse arithmetic | Reuse only the same per-worker inverse L/M allocations.33 bitwise checks pass. Long-case latency1795.7→1123.9ms and repeated allocation faults largely disappear | Ordinary scratch-lifetime support control |
| Allocation repair rescues the long-C flow | Reused long-C3424 remains42–62× slower than matchedC64; mediumC656 has no repeated inverse-allocation faults and still loses toC64 | Separate remaining algorithmic cost |
| Pilot gains can select publication results | ShortC96's pilot improvement does not reproduce; three fresh-process matched A/A cohorts establish the accepted results. Failed cohorts are replaced in full | Measurement protocol |

The numerical GPU flow and existing AMX redesign remain frozen. The scratch control changes allocation lifetime only, retaining sizes, strides, per-chunk zeroing, inverse math, packing, and launch structure. It is recorded as a common support consideration, not counted as the AMX redesign contribution.

The phase/cache model records analytical working-set estimates and installed runtime scheduling. No cache-miss counter was collected. These operator experiments do not establish an end-to-end serving root cause.
