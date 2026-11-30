# CPU-port fairness repairs

This ledger records implementation repairs kept in the final GPU-dataflow baseline. Their improvement is excluded from our architectural contribution.

| Finding | Repair | Evidence |
|---|---|---|
| Prototype fused the coefficient/recompute stages on all grids | Restore GPU NT*H<=256 branch and its separate large-grid stages | Frozen V2 source and seven pinned GPU files |
| Installed stock BF16 pack rejects N128 | Split N only inside a generic library-dot adapter | primitive_probe_matched.json; independent dense-product checks |
| Inverse/weighted-operand rounding diverged from GPU order | Round inverse and beta-weighted operands independently | FP64 recurrence and trained operand validation |
| Readout and tiny-prefill policies diverged from GPU configuration | Use GPU-valid BV64 readout and explicit prefill mode | Source mapping and mode checks |
| Optional observer work appeared in the timed API | Separate two-output core from eight-phase profiling API | Bitwise core/profile check |
| BF16 global intermediates were converted BF16→FP32→BF16 | Pass BF16 tensors to stock products and transpose in BF16 | V3 DTYPE_REPAIR_VALIDATION.json: 34 checks; output/state bitwise match with V2 |
| ATen capability macro differed from the optimized library | Enable the same AVX-512 capability and ordinary compiler flags; check actual vector widths | Final build.json and candidate build.ninja |
| GPU reduction mapping used serial CPU reductions | Map GPU reductions to standard ATen CPU reduction primitives | Final STOCK_PRIMITIVES_VALIDATION.json and independent FP64 recurrence |

Frozen V2 campaigns remain preliminary measurements of their exact older binaries. V3/V4 are preserved portability-audit versions. The current comparison uses the separately frozen V5 baseline after all of the above repairs. Results are never relabeled across binaries.

Final source: research/kda_system/gpu_naive_port_v5_20261111/kda_gpu_port_v5.cpp. Provenance is GPU_SOURCE_RECEIPT.json. Actual experiment scope and measured numerical error are recorded in the final plan and raw worker receipts.
