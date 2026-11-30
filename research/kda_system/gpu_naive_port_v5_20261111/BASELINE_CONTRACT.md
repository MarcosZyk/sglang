# GPU-dataflow CPU-port baseline

The baseline is our CPU port of SGLang v0.5.23's FLA/Triton KDA path at commit 297e54fd105e974cdf401e5b4d20253a22c16f90. It preserves GPU execution organization and uses ordinary CPU library primitives. It is not an upstream SGLang native CPU KDA binding. The installed serving package is sglang-cpu 0.5.22 with our process-local adapter.

## Inherited GPU design

Prefill uses C=64 and 16-token coefficient sub-blocks. Q and K normalization run as separate dispatches and materialize BF16 tensors. The gate prefix is a global FP32 chunk tensor. The GPU condition NT*H<=256 selects the original small-grid coefficient/inverse/recompute fusion. Large grids run separate token/head diagonal, chunk/head inter-coefficient/block-inverse, and U/Z/weighted-key recompute dispatches, with a global BF16 inverse between them.

The full 16-block inverse and its merged matrix-product dependencies remain. BF16 inverse and beta-weighted operands retain the GPU rounding order. The global U, Z, weighted end keys, Delta and incoming-state snapshots remain. A sequence/head/BV32 state stage traverses chunks; an independent chunk/head/BV64 readout follows. BV64 belongs to the GPU readout's original valid set, 64/128.

Single-token decode follows the GPU packed fallback's BV32 work units. Each tile normalizes Q/K and performs separate decay, prediction, correction and readout passes. Prefill is selected explicitly in the benchmark and adapter; the baseline introduces no CPU short-prefill threshold.

## Ordinary CPU portability and fairness

All matrix products use stock PyTorch CPUBlas BF16 pack/BRGEMM or its FP32 dot primitive. The installed library pack interface's N<=64 restriction is handled inside the generic matrix adapter. Native BF16 intermediates enter library products directly, with ordinary transposes where required. Actual FP32 producers are rounded once at the same BF16 boundary as the GPU. Redundant BF16-to-FP32-to-BF16 temporary copies are eliminated as a port repair.

GPU reductions map to standard ATen map_reduce_all/map2_reduce_all; exponentiation uses standard ATen vector exp. Both CPU arms enable -O3, -march=native, -DCPU_CAPABILITY_AVX512 and OpenMP. The baseline checks actual standard vector widths of 16 FP32 and 32 BF16 elements. Standard SIMD and library AMX are part of a competent CPU port and are not our claimed contribution.

Natural-log prefix plus exp replaces the GPU's log2(e)-scaled prefix plus exp2. Warp and tensor-core instructions map to ordinary CPU primitives. Numerical correctness is checked independently against FP64 token recurrence; this is a dataflow port rather than an instruction-order emulator.

Gate/beta preparation, metadata compatibility, canonical FP32 [slot,head,value,key] states, independent-slot validation, untouched invalid slots, fresh output storage, floating-point environment handling and balanced physical-domain placement are shared execution requirements. Full-workspace reuse retains the GPU tensors and barriers; it models allocator reuse rather than our bounded local scratch design.

## AMX redesign boundary

The CPU port does not use custom producer-to-VNNI conversion, blocked state packing, a state-dependent residual solve, chunk-local state/readout streaming, ragged-owner balancing, a private executor, or a hand-written SIMD state recurrence. These KDA execution changes belong to the candidate.

The primary campaign compares naive C64 with AMX C64, using the unchanged full model worker team for decode. It excludes chunk-size selection and caller8 from the primary numerator. Existing optimized project references and historical ratios retain their original labels.

The timed boundary starts with BF16 QKV and activated FP32 log gates/beta, and includes normalization, every KDA numerical stage, FP32 state updates and fresh output allocation/return. Raw-gate activation is shared outside this core. Complete-model and SLO claims require measurements at those broader boundaries.

## Evidence discipline

GPU source snapshots and Git-blob checks are retained in reports/kda_system/gpu_naive_port_20261111/GPU_SOURCE_RECEIPT.json. Build, validation and paired campaign receipts freeze source, binary, compilation flags, workload IDs and actual worker placement. Baseline A/A controls, raw latency and observer-separated phase profiles are retained. Campaigns acquire the shared pipeline flock before pausing conflicting project services and restore their initial state on exit.
