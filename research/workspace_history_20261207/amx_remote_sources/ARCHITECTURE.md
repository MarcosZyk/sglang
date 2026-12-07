# Architecture-driven position: KDA backend graph on AMX

The paper's target is the complete `RadixLinearAttention.forward` execution graph: short convolution, KDA input preparation, recurrence core, and backend state/output handoff. Input/output projections and MoE are adjacent layer work and must use competent common CPU implementations in graph comparisons. This document analyzes one graph design point: **turning channelwise KDA producers into AMX-ready operands without unnecessary materialization at the serving-state boundary**. A GPU chunk decomposition supplies the mathematics; the contribution must be a concrete AMX graph transformation with a measured resource regime. The 2026-11-27 [kernel and graph audit](short_conv_support_20261127/GRAPH_KERNEL_AUDIT_20261127.md) records the current serving paths and three nested timing boundaries.

The general observation that AMX differs from GPUs is established architectural motivation. It cannot carry novelty by itself. The same is true of fusion, packing, canonical state, vector/matrix cooperation, and choosing a chunk size. The claim must specify the KDA transformation and compare its execution against strong alternatives.

## What the two supplied papers establish

| Source and review depth | Architectural characterization | Custom execution | How we use it |
|---|---|---|---|
| [Chorus, SIGOPS ATC 2026](https://www.ruichuan.org/papers/chorus-atc26.pdf), full PDF inspected | Section 3.2/Figure 4 accounts for PackKV, QK, softmax and SV. Packing plus softmax is 55.4% in its measured per-core attention loop. It also analyzes bandwidth, cross-core combine, framework overhead and CPU/GPU gaps. | Section 4.4 uses adaptive prefix partitioning, guarded routed/shared expert fusion, and AVX chunk-pipelined AllReduce. | Follow the characterization → mismatch → customized execution → crossover methodology. Credit packing, fusion and workload-aware partitioning. Its softmax/MoE/collective measurements are not our KDA measurements. |
| [InfAMAX, IEEE CAL 25(1), 198–201](https://doi.org/10.1109/LCA.2026.3693303), metadata and verified abstract | Abstract attributes limited practical AMX efficiency to bursty accesses/LFB pressure and multi-socket synchronization. | Abstract describes decoupled tile pipelining, multilevel adaptive prefetching, NUMA affinity and shape-aware partitioning. | Treat memory delivery and resource management as established prior. We implement neither a new prefetcher nor NUMA policy. Full-text retrieval failed, so exact kernel-level overlap remains unresolved. |

Chorus was identified from the supplied Ruichuan Chen homepage. Bibliographic entries record its authors and DOI `10.1145/3828523.3857065`. InfAMAX metadata was cross-checked with Crossref, OpenAlex and Semantic Scholar. Multiple IEEE PDF paths returned HTTP 418 after retries; the DOI landing page returned an empty body. The archive retains these failures and the abstract source, rather than labeling abstract review as full-text review.

## An important architecture nuance

Intel's [programming reference](https://cdrdv2-public.intel.com/671368/architecture-instruction-set-extensions-programming-reference.pdf), reference 319433-047, December 2022, Chapter 3 §3.1 (PDF page 103), describes:

- Palette 1: eight TMM registers, 8 KiB in total, maximum 16 rows × 64 bytes per tile.
- Host-controlled blocking, loop indices, pointers, tile loads/stores and multiply commands.
- Synchronous AMX instructions in the host instruction stream.
- Explicit permission for host/AMX interleaving and parallel use of host resources, including AVX-512.

Therefore, the broad statement that AMX and AVX-512 **can never overlap** is not an architectural fact supported by this primary reference. Chorus's strict-order phase profile is useful as an account of its measured execution. Our manuscript discusses producer dependencies in the implemented program. We do not claim hardware-wide serialization, prove instruction overlap, or infer idle TMUL time from summed worker-time fractions.

## Concrete mismatch and design

For one head, the outgoing KDA chunk obeys

```text
W[j,k] = normalized_key[j,k] * product(alpha[u,k] for u > j)
d[k] = product(alpha[u,k] for all u)
S_out[V,K] = S_in[V,K] * d[None,:] + Delta[C,V]^T @ W[C,K]
```

`Delta` contains actual feedback deltas from the preceding solve/recurrence. Replacing it with arbitrary value vectors changes the operator. Channelwise decay cannot be factored into a single scalar gate in general.

A matrix-oriented CPU implementation can first materialize weighted FP32 operands, transpose the FP32 state, convert/pack for BRGEMM, update scratch state, and restore the serving layout. A GPU chunk formulation makes matrix parallelism available, but copying this tensor boundary to a CPU does not remove host preparation. Conversely, conventional SIMD recurrence avoids tile preparation but traverses the state for each token.

The implemented AMX redesign performs a reverse 128-channel decay scan, weights each key row, converts to BF16, and writes adjacent chunk rows directly into the VNNI B operand. It gathers delta columns into BF16 A, scales canonical state columns, and accumulates through BRGEMM into the indexed FP32 state. This joins the mathematical producer with the required consumer format. A fixed policy uses SIMD for stream lengths at most 16; the integrated C32 core and isolated C64 outgoing stage have separately declared boundaries.

Canonical `[V,K]` state itself is inherited. The inspected SGLang GPU state kernel already allocates `[BV,BK]` state tiles, accesses a `(V,K)` state matrix, and transposes dot results for updates. See `sglang_operational__kernels__ops__attention__fla__chunk_delta_h.py.txt`, lines 101–108, 166–186 and 306–316, under `reports/kda_amx/2026-11-03/sources`. The newer inspected KDA source likewise reads `(V,K)` at lines 831–852. Therefore we do not describe GPU code as universally K-first or inherently requiring an FP32 state transpose. The materialized CPU control is a tested execution alternative, not a faithful timing reproduction of a GPU kernel.

## Measurements supporting the architecture argument

The following are earlier kernel/stage controls, not complete backend-graph or seven-metric serving comparisons. The current graph and serving boundaries are reported in the linked 2026-11-27 audit.

[architecture_characterization.py](architecture_characterization.py) derives a [machine-readable characterization](../../reports/kda_system/architecture_characterization.json) and [figure](../../reports/kda_system/architecture_characterization.png) from existing records. It runs in Docker and adds no timing samples.

| Evidence | Result | Supported inference |
|---|---|---|
| Direct C64 phase diagnostic, one trained 1024-token image | Weighting plus operand packing: 74.5% / 75.0% at 16 / 64 workers | Producer preparation is substantial accounted CPU work; accelerating GEMM alone does not address it. |
| Seven image cases, same AMX and BF16, materialized/direct outgoing | Geometric mean 1.332× / 1.085× at 16 / 64 workers | The combined packing/orientation redesign helps a qualified regime independently of merely enabling AMX. Per-case median ratios at 16 workers range 1.200–1.548×, so this ablation is not a claim that every case passes 1.30×. |
| Same-AMX full-core orientation comparison | Geometric mean 0.972× / 0.926× at 16 / 64 workers | Canonical incoming gather can lose; eliminating every transpose is not a general optimization rule. |
| Outgoing vs strongest tested CPU including capped BF16 | At 16 workers: geometric mean 1.466×, seven cases pass 1.30× in all three process ratios | The project's single-kernel performance criterion is met in trained image-conditioned geometry. |
| Fixed 1024-token resource sweep | Direct stage 37.421/9.333/2.494/1.319/1.246 ms at 1/4/16/32/64 workers | Scaling flattens; more workers do not preserve the same relative gain. |

Phase fractions normalize the sum of componentwise median worker-time totals over seven instrumented windows. They exclude common scratch allocation/release. They are not medians of per-window fractions, critical-path utilization, or DRAM traffic. The materialized control's BRGEMM helper includes operand packing; the direct BRGEMM region consumes already packed operands. Those names are not equivalent pure-matmul regions.

A FP32 128×128 state is 64 KiB, eight times the palette-1 tile capacity. C64's two BF16 operands occupy 32 KiB. These logical sizes explain why CPU memory representations and tile blocking exist; they do not establish a cache miss or LFB bottleneck. The common allocator still reserves 520 KiB at C64, including buffers unused by the isolated stage. The existing diagnostic has no PMU/LFB/traffic counters. InfAMAX's LFB explanation must not be imported as a measured root cause for this kernel.

## Novelty and scope relative to prior work

- **GPU KDA:** reuse its channelwise recurrence, chunk factorization and solve. Contribute the reverse-decay-to-AMX-packed-operand construction and qualify its benefit with CPU controls. GPU canonical state and generic fusion remain prior.
- **CACPU/Chorus causal attention:** their score/softmax merge does not directly evaluate channelwise delta feedback. Their packing and partitioning principles can transfer. Different equations do not prove those principles fail, and timing a different operator would be an invalid comparator.
- **InfAMAX:** its advertised memory-delivery and resource policies can complement this producer transformation. Exact implementation overlap requires the full text; absence from its abstract is not proof of absence from its implementation.
- **VLM versus LLM:** KDA is shared. Image observations supply larger and variably grouped new-token bursts; independent requests and several images in one recurrent stream have different ownership. Modality itself is not operator novelty.
- **Long agent contexts:** KDA state is fixed size, but K3 also uses MLA and substantial weights. Our 128K/256K histories check the recurrent operator; they do not establish a full-agent SLO.

The current evidence supports a specific architecture-aware KDA recurrence result and a qualified A3B serving measurement. The latest paired serving arms still share the short convolution, gate preparation, and backend handoff, so they do not yet establish that a distinct AMX **graph structure** wins at the complete backend boundary. Nor does the evidence establish universal GPU-design failure, H20 parity, exhaustive first-work novelty, or an implementation-level InfAMAX exclusion. The next graph-level ablation must keep common projection/MoE/convolution efficient, compare producer and core changes separately and together, and report the fixed seven metrics after the graph timing.

## Reproduction and provenance

Run inside the existing research container:

```sh
docker exec -w /workspace amx-explore python research/kda_system/architecture_characterization.py
```

The input hashes are recorded in `architecture_characterization.json`. Reference PDFs and extraction text are retained in `reports/kda_system/architecture_review`; the scoped archive excludes downloaded reference PDFs/HTML while keeping text, metadata and retrieval receipts. No kernel code, binary, frozen chunk policy, raw timing windows, host settings or healthy serving container is changed by this revision.
