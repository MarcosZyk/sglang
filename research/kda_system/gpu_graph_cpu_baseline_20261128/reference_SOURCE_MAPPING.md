# GPU source → CPU port → AMX KDA redesign

Source anchor: SGLang v0.5.23, commit 297e54fd105e974cdf401e5b4d20253a22c16f90. The seven verified GPU snapshots are preserved under reports/kda_system/gpu_naive_port_20261111/gpu_sources/python/sglang/kernels/ops/attention/fla/. Our CPU port is the baseline; upstream does not provide this CPU KDA binding in the audited release.

| KDA operation | GPU source | CPU port preserves | AMX redesign changes |
|---|---|---|---|
| Q/K normalization | kda.py and l2norm.py | Two global BF16 results and two dispatches; standard CPU reductions | Produce operands for their local consumer |
| Gate prefix | kda.py and cumsum.py | Global FP32 chunk prefix; natural-log CPU equivalent | Local decay products and prepared operands |
| Diagonal coefficients | chunk_intra_token_parallel.py | Token/head programs; FP32 diagonal 16 columns and BF16 Aqk; standard reduction primitive | Chunk-local causal coefficient construction |
| Inter coefficients/inverse | chunk_intra.py | Stock matrix products and full 16-block merged inverse | Direct solve for the state-dependent residual |
| Small-grid fusion | kda.py | Unchanged NT*H<=256 condition | Ownership and working-set lifetime determine fusion |
| U/Z/weighted keys | kda.py recompute_w_u_fwd | Global BF16 tensors; separate large-grid dispatch | Produce and consume local operands with custom packing |
| State update | chunk_delta_h.py | Sequence/head/BV32 work units, chunk traversal, global snapshots and Delta | State ownership and local streaming |
| Readout | kda.py chunk_gla_fwd_kernel_o | Independent chunk/head/BV64 grid | Consume local residual/state with fused readout |
| T1 decode | fused_recurrent.py packed fallback | BV32 tasks; repeated per-tile normalization; separate decay/predict/update/readout passes | Retain a state row through fused SIMD recurrence |
| Ragged batch | GPU chunk/sequence grids | Ordinary static CPU mapping of the inherited grids | Balance independent sequence/head owners |

The CPU port already uses stock AMX BF16 dots and AVX-512 ATen vector primitives. BF16 dtype preservation, SIMD capability flags, stock packing constraints, gate activation, slot safety and CPU affinity are ordinary execution repairs. They do not contribute to the measured redesign speedup.

The main comparison holds C64 and the full model worker team fixed. C32 selection and caller8 scheduling have independent historical evidence and are not silently combined with the same-C64 core result. Baseline source never imports a project-optimized KDA library. The serving adapter selects either implementation explicitly and shares gate/beta preparation.
