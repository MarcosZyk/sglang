## Primary balanced-core revision

The primary resource/workload specification is now [BALANCED_DESIGN.md](BALANCED_DESIGN.md): local heads 12/24/48/96, balanced physical cores 32/48/64/80/96, and genuine trained complete-layer experiments. The earlier 16-worker/TP descriptions below are historical supplemental evidence with different affinity/runtime. Use [the current reproduction workflow](BALANCED_REPRODUCE.md); the old single-container all phase is disabled because the two affinity settings differ. See [current results](REPORT.md).

# Canonical KDA state execution on AMX

The research question is how AMX should execute channelwise delta-state updates when image observations arrive as token bursts and later calls retain indexed recurrent state. GPU chunk factorization, CPU recurrence, GPU canonical `[V,K]` state, and AMX GEMM already exist. The contribution joins KDA's reverse channelwise decay producer with BF16 conversion and AMX pair interleaving at the preparation/state boundary. [The architecture characterization](ARCHITECTURE.md) connects the supplied Chorus/InfAMAX papers, Intel's primary reference, the execution mismatch and measured ablations.

AMX palette 1 has eight tiles totaling 8 KiB; a FP32 128×128 state is 64 KiB. Host producers must supply packed BF16 tile operands. These logical sizes explain the representation boundary, without diagnosing cache misses. Intel permits host/AMX interleaving and parallel AVX-512 resource use, so our motivation concerns implemented dependencies rather than a hardware-wide ban on overlap. Chorus establishes packing/vector-phase and workload customization prior; InfAMAX's verified abstract establishes memory-delivery and NUMA-policy prior. Exact InfAMAX implementation overlap remains open because its full text was unavailable.

## Operator and decomposition

For a head, state is FP32 `[V,K]`. At token t:

```text
S_decay = S_previous * alpha_t[None, :]
delta_t = beta_t * (v_t - S_decay @ k_t)
S_t = S_decay + delta_t[:, None] * k_t[None, :]
o_t = S_t @ q_t
```

Q/K are normalized from BF16 sources in FP32, epsilon 1e−6; Q has scale 128^−0.5. Gates are channel-dependent. A scalar-decay shortcut cannot express unequal channel factors. The full chunk core uses SIMD coefficients and a triangular delta solve, then matrix state/output products. These mathematical steps follow Kimi Linear/FLA.

For a chunk of C tokens, the outgoing phase expands exactly into:

```text
K_weighted[j,k] = k[j,k] * product(alpha[u,k] for u > j)
column_decay[k] = product(alpha[j,k] for all j)
S_out = S_in * column_decay[None, :] + Delta^T @ K_weighted
```

Actual delta rows are upstream solve/recurrence outputs. Substituting raw value rows changes the operator and is not a valid benchmark.

## Execution design

A reverse channelwise decay scan constructs weighted keys directly in BF16 VNNI-pair format. Delta columns gather directly into the BF16 A operand. ATen/oneDNN BRGEMM accumulates the product into canonical `[V,K]` state. Persistent state stays FP32. This avoids a live weighted FP32 matrix and a FP32 state transpose in the outgoing phase.

One worker owns each sequence/head task. State aliases the serving pool; only live indexed slots are updated. Slots marked −1 produce zero output. Duplicate live slots reject before any mutation. Empty streams, tails and strided token/head QKV are supported. The caller must ensure exclusive ownership across concurrent invocations; intra-call validation does not establish cross-call concurrency safety.

A fixed policy uses SIMD recurrence for stream length ≤16 and canonical C32 matrix execution otherwise. It was frozen from separate design seeds. The isolated outgoing headline uses fixed C64; larger chunks reduce outgoing preparation overhead but increase full-core coefficient/solve costs. C16/32/64 controls and full-core C64 variants are all measured. No isolated-stage speedup is presented as default-policy serving gain.

Direct outgoing operands occupy 4CD BF16 bytes plus channel scratch. The current shared scratch allocator still reserves 194.5/298/520 KiB per worker at C16/32/64, with some unused buffers. Avoiding particular materializations does not imply minimum allocated workspace, DRAM savings, or a measured cache-traffic reduction.

## Tensor-parallel deployment

Chorus motivates bounded distributed TP to aggregate per-token AMX capacity. SGLang K3's attention group shards independent KDA heads and their gate/convolution/state parameters. TP1/2/4/8 yields 96/48/24/12 heads and 6/3/1.5/0.75 MiB of active FP32 state per layer/request/rank. The per-head matrix shape stays fixed; the number of local tasks changes. KDA state update remains rank-local, while row output projection is summed at the attention boundary.

[TP_DESIGN.md](TP_DESIGN.md) specifies the unchanged direct producer on head shards, trained projection/collective validation, two controlled single-host CPU-budget views and the required real multi-node SLO campaign. Head partitioning, TP width selection and collective pipelines are prior techniques. Current Gloo loopback trials test shape and communication exposure on this host; they cannot establish aggregated node bandwidth or full-model SLO.

## SGLang contract

The process-local adapter targets the actual installed ordinary extend/decode kernel wrapper. It accepts supported raw or activated gates and beta sigmoid, preserves selected state aliasing, and rejects unsupported tracking/speculative requests before mutation. Snapshot capability is explicitly disabled. The adapter validates kernel-interface semantics, not a full scheduler, HTTP server, or complete K3 inference path.

## Numerical contract

BF16 temporary operands introduce approximation; accumulation and retained state remain FP32. Scoped FTZ/DAZ applies equally to controls and restores prior worker state. The GPU path may round normalized Q/K to BF16, while this operator normalizes BF16 sources in FP32. Numerical agreement with the declared FP64 oracle does not establish exact GPU precision compatibility or answer quality.

155 independent mathematical checks and 33 installed-wrapper/continuation/causality/rejection checks pass. Trained first-attention output/state maximum normalized RMS is 0.266%/0.143%; after trained output projection it is 0.386%. Long-history maximum is 0.723% against a previously FP64-validated FP32 chunk reference. No universal error bound or full-model accuracy claim is made.

## Evaluation and supported result

54 sequential controlled processes cover synthetic lengths/tails/ragged batches, head groups, pool sizes, seven native image cases, and worker counts 1/4/16/32/64. Each condition has three processes per ISA and seven randomized timing windows with state reset outside timing. AMX-disabled BF16, FP32, tuned SIMD, published portable recurrence, dense-coefficient and same-AMX materialized controls strengthen the denominator. Pool cloning is retained as an integration ablation and excluded from the headline.

At 16 workers, seven pinned trained K3 image subgraphs yield 1.41–1.53× median outgoing speedups, geometric mean 1.466×; all three process ratios pass 1.30× in every case. At 64 workers the geometric mean is 0.995×. Across all native resource/case cells, the complete-core geometric mean is 1.140× and the same-AMX outgoing materialized/fused ratio is 1.202×. At 16/64 workers the same-AMX materialized/direct outgoing geometric means are 1.332×/1.085×, while complete-core materialized/canonical ratios are 0.972×/0.926×. The direct C64 diagnostic assigns 74.5%/75.0% of accounted worker time to weighting and packing. These fractions exclude allocation/release and are not critical-path utilization. The crossovers support a phase-specific producer redesign, rather than removing every transpose or assuming more workers universally help. No LFB, traffic or instruction-overlap counters were collected.

The trained path includes the entire 27-layer MoonViT tower/projector and first attention branch. Deterministic images span resolutions, aspects, multiple images in one stream and ragged/multiple requests. It omits conversational text, other decoder layers, MLA/MoE, generated answers and task accuracy. 128K/256K operator histories do not establish full-agent serving SLO. See the [report](REPORT.md), [literature position](LITERATURE.md), and [paper](../../paper/main.pdf) for the evidence and remaining scientific gates.
