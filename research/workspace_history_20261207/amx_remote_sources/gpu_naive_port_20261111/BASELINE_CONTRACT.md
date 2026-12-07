# SGLang GPU-dataflow CPU port: baseline contract

The baseline is our newly implemented CPU port of SGLang's GPU FLA/Triton KDA dataflow at v0.5.23 (commit 297e54fd105e974cdf401e5b4d20253a22c16f90). It is not an official SGLang CPU KDA implementation. It does not call the project's optimized KDA kernels. Source snapshots and Git-blob checks live in reports/kda_system/gpu_naive_port_20261111/GPU_SOURCE_RECEIPT.json.

## What is inherited from the GPU

The primary prefill baseline uses C64, 16-token coefficient sub-blocks, distinct Q and K normalization launches, and an FP32 chunk-local gate prefix. The unchanged GPU condition NT*H<=256 selects its small-grid fusion. Large grids run separate token/head diagonal coefficients, chunk/head inter-coefficients and block inverse, and U/Z/weighted-key recompute. Large grids store the inverse in a global BF16 tensor. Small grids retain the GPU's existing coefficient/inverse/recompute fusion.

The inverse retains the GPU's 16-block forward substitution and merged-inverse matrix-product dependencies. Beta-weighted operands and the inverse are rounded separately before the BF16 products. It is not replaced by our state-dependent residual solve.

A separate sequence/head/32-value-row stage traverses the chunks, stores BF16 incoming-state snapshots and Delta, and updates persistent FP32 state. Readout is another chunk/head/value-tile stage. The port chooses the GPU's valid 64-row readout configuration (GPU candidate set is 64 or128). The recurrent single-token decode uses the GPU packed-decode fallback's 32-value-row work units, repeats Q/K normalization per tile, and applies distinct decay, prediction, correction and readout operations to that tile.

Single-token decode and prefill are distinct execution modes. Prefill benchmarks explicitly request prefill. There is no AMX-dependent threshold that selects recurrent prefill.

## Ordinary CPU execution adaptations

Matrix dots use PyTorch CPUBlas's stock BF16 conversion/pack/BRGEMM. The installed oneDNN transform accepts N blocks through64; wider dots are split only inside this generic matrix primitive. This interface constraint is verified separately and is not a KDA design contribution. FP32 inverse products use the stock FP32 dot primitive. Generic ATen elementwise exp and compiler vectorization are allowed: the baseline is not artificially deprived of the CPU library's SIMD or AMX capability.

No custom producer-to-VNNI transform, state layout conversion, cache-capacity tuning, whole-head streaming, ragged balancing, private executor, caller participation, or hand-coded SIMD state recurrence is imported. Ordinary scoped floating-point environment handling and hardware release are shared execution necessities.

Natural-log cumsum plus exp replaces the GPU's log2(e)-scaled cumsum plus exp2. Warp/tensor-core instruction association becomes the stock CPU equivalents. This is an algorithm/dataflow port, not an instruction-exact CUDA emulator; agreement is checked against an independent FP64 token recurrence.

The port consumes already activated FP32 log gates and beta at the shared numerical-core boundary. Raw gate activation, model compatibility repairs and CPU metadata adaptation must be identical when comparing complete wrappers. The baseline does not claim to implement every optional SGLang GPU backend, CUDA graph path, or fused convolution/gating path.

## Shared fairness conditions

Canonical [V,K] FP32 persistent state comes from the GPU interface. Both CPU arms preserve caller inputs and return fresh output storage; invalid slots return zeros. Bounds, sequence metadata, independent slots and continuation semantics are validated before state writes. These compatibility/correctness repairs are not academic gains.

Workspace reuse caches the full GPU-style global intermediates by geometry, retaining all phase barriers. It models ordinary allocator reuse, not chunk-local streaming or cache-aware scratch reduction. Real conversion/packing and output allocation remain inside complete-operator timing.

Primary comparison: naive C64 versus AMX redesign C64. A separate C32 arm isolates additional chunk selection. The old kda_flow.reference is labeled AMX redesign, never this naive GPU port. Historical v10 results remain unchanged and must not be relabeled as new-baseline speedups.

Before accepted timings: validate stock BF16 products, FP64 recurrence, trained activations, ragged/empty tails, continuation, invalid/unused slots, input immutability, output ownership, and malformed metadata rejection. Freeze source/binary hashes and workload IDs, acquire the shared pipeline lock before standby changes, verify balanced32/48/64/80/96-worker binding, retain A/A controls and raw latency, and restore project services on exit.
