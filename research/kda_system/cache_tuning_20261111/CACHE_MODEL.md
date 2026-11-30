# Cache and SIMD model for AMX KDA

This tuning round keeps the KDA algorithm, BF16 operands, FP32 state, and request/head ownership fixed. It varies the lifetime and physical layout of local data, then measures both individual phases and the complete numerical operator. The unchanged GPU-dataflow CPU port remains the serving reference.

## 1. Chunk size balances two kinds of work

For a request/head with L appended tokens and chunk size C, normalization and the token-state matrix products require approximately linear total work in L. Packing an existing Dv-by-Dk memory is paid once per chunk. Coefficient construction and triangular solving have approximately C-squared work per chunk.

A useful per-token cost is

t(C) = a/C + b + c C,

where a is fixed state-interface work, b is token-linear work, and c is the combined coefficient/solve cost per token pair. Its continuous minimum is C* = sqrt(a/c). The executable choices are discrete (16, 32, 64, 128), and matrix throughput, tails, cache conflicts and output initialization modify their actual costs. This is a restricted execution model, not a proof of global optimality.

The GPU's preparation graph has roughly B*H*ceil(L/C) programs, so extra work per chunk can buy sequence-level parallelism. The AMX streaming path has B*H owners. Once those owners occupy the useful CPU workers, reducing work per owner matters more than increasing the chunk grid.

## 2. Allocated scratch is not a cache working set

Hardware read from sysfs:

- L1D: 48 KiB, 64 sets, 12 ways, 64-byte lines.
- L2: 2 MiB per physical core.
- FP32 memory per H/D128 head: 64 KiB.
- FP32 corrections for C64/D128: 32 KiB.
- The preserved C64 canonical scratch allocation is approximately 392.5 KiB. Direct incoming BF16 production reduces explicit scratch to 328.5 KiB at C64 and 170.5 KiB at the selected C32, beside the persistent 64 KiB memory.

The full scratch allocation does not need to fit L1. Different phases consume different arrays; fixed memory and the complete phase workspace fit L2. A capacity argument must identify the data reused within a phase, its stride, and competing streams.

## 3. Keep the current correction row in SIMD registers

The triangular recurrence for a correction row is

delta_i = rhs_i - sum_{j<i} A_ij delta_j.

Different value coordinates are independent, while the j order is retained for each coordinate. A 128-coordinate current row uses eight ZMM registers. The new solve initializes those registers once, performs the ordered FNMAs against previous rows, and stores the current row once. The original loop repeatedly loads/stores that current row for each j.

For M=C(C-1)/2 token pairs, the source-level current-row read/write term is 8*Dv*M bytes. Removing it saves about 1.97 MiB of local load/store traffic at C64/Dv128. This counts logical CPU instructions, not measured DRAM bytes; compiled-code inspection and phase timing are needed to assess its runtime effect.

A smaller value panel R reduces the logical reusable corrections to about 4*C*R bytes, but also leaves only R/16 independent vector FMA chains. If a dependent FMA has latency ell cycles and the core can issue u vector FMAs/cycle, a useful issue-rate bound is

v_FMA(R) <= min(u, (R/16)/ell).

Thus an L1-fitting panel can lose throughput when it exposes too few independent accumulators. Narrowing the panel also repeats coefficient traversal ceil(Dv/R) times. The screening compares R=32/64/128 with identical arithmetic order, so fewer vector chains and repeated coefficient reads must be considered together with capacity. Hardware rates ell and u are model parameters; they are not fabricated PMU measurements.

## 4. Account for L1 set mapping, not only capacity

A correction row has 128 FP32 values, so its stride is 512 bytes, or eight cache lines. With 64 L1 sets, the first line of a fixed value fragment cycles over

64 / gcd(64,8) = 8 sets.

Ignoring other arrays, each of those sets receives approximately C/8 row lines. At C128 this is 16 lines per set, exceeding 12 ways. Reducing the value panel does not change the row-to-set period. A small logical panel can therefore exceed associativity even when its total bytes are below 48 KiB.

Padding each physical row to 144 FP32 values changes its stride to 576 bytes, or nine lines. Since gcd(64,9)=1, row starts visit all 64 sets. The unused padding is excluded when producing the dense BF16 matrix operands, so the mathematical operator is unchanged. The completed same-pointer phase experiment compares padded/unpadded layouts at fixed C and fixed R, with identical input pointers and one shared backing allocation. Layouts are bitwise equal and also checked against independent FP64 solves. At C128/R64, dense stride128 takes 0.029690 ms and padded stride144 takes 0.027204 ms; the median same-process gain is 1.0875x, with a three-process range of 1.0810–1.0932x. At the selected C32/R128, the ratio is 0.9879x. This controlled layout intervention supports the larger-chunk set-conflict explanation; no cache-miss count is available.

This capacity/set model predicts where padding can help, not that padding always wins. It increases allocation size, and panels with fewer accumulators still face the FMA issue constraint.

## 5. Produce incoming BF16 operands directly

The old canonical path writes weighted key/query rows into FP32 r[2*C,D], reads them again, then converts them to BF16 rb. The new producer applies the same inclusive decay products and emits BF16 rb immediately. At C64/D128 it removes a 64 KiB FP32 matrix and its 128 KiB logical write/read traffic per chunk. FP32 normalized keys, queries and decays remain available for stable coefficient construction.

This is a local operand-production improvement; it does not assert that all removed traffic was DRAM traffic. Scratch lifetime, L2 reuse and interactions with the other phases are tested by an isolated producer arm and a combined arm.

## 6. Output pages are part of the operator

The prefill owners write different head fragments of the same token-major output pages. Allocation with no prior page touch can expose many workers to the same page faults. The controlled diagnostic compares zero-initialized output, empty output and empty output with page pre-touch. All produce identical outputs and state.

In the second screen, empty output was much slower at L=6843; pre-touch restored the usual range. Therefore omitting initialization is not a valid automatic I/O optimization. Primary comparisons retain the same zero-initialized policy in the current AMX candidate and the GPU-dataflow CPU port. Allocation-policy ratios are not presented as cache-kernel design gains.

## 7. Frozen selection and complete-operator confirmation

The final selection keeps one global C32, a full 128-value row in eight ZMM registers, query/key vector reuse, and direct incoming BF16 production. Padding and compiler barriers remain disabled because neither supplies a stable selected-C32 benefit. The choice was frozen before held-out short-singleton and B4 confirmation, and before the remaining 32/48/64/80/96-worker measurements.

The accepted aggregate contains 13 geometry/core cells, each with three fresh-process observations. At 64 workers, complete KDA prefill is 1.687–3.056x faster than the faithful GPU-dataflow CPU port, with a 2.373x geometric mean. Relative to the preserved earlier AMX C64 path, this round gives 1.173x. Tuned C64 remains competitive in batches; this evidence selects a useful global configuration rather than proving C32 is best for every request. The long-input profiles still leave 7.1–7.9 ms outside the owner loop, so further local solve reductions cannot remove all operator latency.

The original rejected GPU A/A geometry and all raw observations are retained; its complete repeated three-process cohort supplies the accepted result. Each reported speedup is the median of same-process ratios, independently from the median raw latencies. No historical speedups are multiplied.

## 8. Evidence and limits

Sources, binaries, inputs and plans are frozen before timing. All tests execute in Docker with balanced worker binding across the user's three physical groups. Timing campaigns share the pipeline lock and pause/restore only the project's standby containers.

Observer clocks are compiled into separate profiling libraries and excluded from speedup measurements. Profiles retain critical-worker phase time, worker CPU time and off-CPU time. Randomized identical-path A/A controls gate accepted ratios at 5% maximum per-process deviation. The final campaign uses three fresh processes per core budget.

The container rejects perf_event_open even though perf_event_paranoid is -1. No host setting is changed. Cache explanations are supported by address/layout reasoning and phase-controlled timing, not claimed PMU measurements. ServeGen supplies geometries; operands are captured trained A3B layer0 rows, repeated beyond4096 tokens. No full-model, GPU-device or production-payload claim follows from these operator measurements.
