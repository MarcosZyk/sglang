# GPU source → naive CPU port → AMX redesign

The source anchor is SGLang v0.5.23, commit 297e54fd105e974cdf401e5b4d20253a22c16f90. GPU files are preserved with Git-blob verification under reports/kda_system/gpu_naive_port_20261111/gpu_sources. The installed serving package remains sglang-cpu0.5.22 with the project's compatibility adapter; this new port is not upstream CPU KDA.

| Operation | Pinned GPU source | Naive CPU port | AMX redesign |
|---|---|---|---|
| Q/K normalization | kda.py: chunk_kda calls l2norm_fwd twice | Two dispatches; global BF16 Q/K | Normalize for the local chunk consumer |
| Gate prefix | kda.py: chunk_kda_fwd; cumsum.py | FP32 global chunk prefix; natural exp substitution | Local recurrent decay products and chunk operands |
| Diagonal coefficients | chunk_intra_token_parallel.py | Token/head programs write FP32 diagonal16 columns and BF16 Aqk | Chunk-local causal coefficients |
| Inter coefficients/inverse | chunk_intra.py: inter_solve_fused | Ordinary library dots,16-block inverses and full merged inverse | Solve the state-dependent residual directly |
| GPU small-grid fusion | kda.py: NT*B*H<=256 | Same condition; diagonal/recompute fused only there | CPU cache/resource ownership determines fusion |
| U/Z/weighted keys | kda.py: recompute_w_u_fwd | Global BF16 intermediates; separate large-grid dispatch | Generate/consume local operands, direct producer packing |
| State recurrence | chunk_delta_h.py: h_blockdim64 | Sequence/head/BV32; traverse chunks; save incoming snapshots and Delta | Retain canonical state ownership and stream chunks |
| Readout | kda.py: chunk_gla_fwd_kernel_o | Separate chunk/head/value grid, GPU-valid BV64 configuration | Combine required projections/products and local readout |
| T1 decode | fused_recurrent.py: packed_decode_kernel fallback | BV32 tasks; normalize per tile; distinct decay/predict/update/readout loops | One state row retained in SIMD registers through the recurrence |
| CPU runtime | GPU hardware dispatches CTAs | Ordinary full ATen/OpenMP model team | Balance independent head owners; caller8 for the validated B1 decode geometry |

## Baseline adaptations shared or excluded from contribution

Stock CPUBlas BF16 dots already invoke AMX. Generic ATen elementwise math and compiler vectorization are enabled. The installed pack primitive's N<=64 interface restriction is handled inside the generic matrix adapter; the numerical tests cover wider products through this adapter. The baseline has no hand-coded VNNI conversion or state transpose.

Gate/beta activation, FP32 state pool ownership, independent-slot validation, invalid slots, fresh zero-initialized outputs, immutable caller inputs, FTZ scope, and balanced host-core placement are shared correctness/execution conditions. CUDA/warp/tensor-core instructions become ordinary CPU library calls. No runtime-interference repair is reported as a design gain.

The measured core starts with activated gates and beta, and includes Q/K normalization, all prefill or decode math, state updates, and fresh output allocation/return. This is not a comparison of every optional SGLang GPU backend or raw-gate/convolution fusion. GPU timing is not inferred from this CPU port.

Ordinary full-workspace reuse retains global prefixes, matrices, states and phase barriers. It does not implement our chunk-local scratch footprint or producer/consumer lifetime redesign. Prefill is compared at C64 first; the C32 result is a separate parameter-selection refinement. Decode C64 denotes the same primary operator arm; chunk size does not enter T1 recurrent arithmetic.

## Version and evidence discipline

Prototype_v1 is archived after its primitive API failure. Later build/validation receipts are keyed by source hash. The accepted two-output core has no observer clocks or diagnostic tensor allocation; phase profiling uses a separate entry and passes the same-math check. Original project sources/binaries and all v10 results remain unchanged.

No former ratio is relabeled as a naive-port speedup. New claims require the frozen paired campaign, A/A controls, actual balanced-worker verification, raw samples and restored project services.
