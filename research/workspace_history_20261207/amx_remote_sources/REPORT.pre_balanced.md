# AMX KDA: implemented study and ICML working paper

The supported contribution is **direct canonical outgoing-state execution for KDA at a 16-worker budget**. Seven image workloads processed through pinned trained K3 vision/projector/first-attention weights achieve **1.41–1.53× median kernel speedup**, geometric mean **1.466×**, against the best tested SIMD/FP32/AMX-disabled BF16 controls. **7/7** exceed 1.30× in all three process ratios. The 64-worker geometric mean is **0.995×** with regressions. This establishes a qualified kernel regime, not a universal AMX or full-model advantage.

The deliverables are the [ICML-format source](../../paper/main.tex), [PDF](../../paper/main.pdf), [implementation and reproduction guide](README.md), [full result tables](../../reports/kda_system/results.md), and [machine-readable summary](../../reports/kda_system/summary.json), [audited archive](../../reports/kda_system/amx_kda_icml_artifact.tar.gz), and [workspace audit](../../reports/kda_system/final_audit.json). The PDF is a complete working research draft. Full trained-model quality and request-level SLO evidence remain necessary before submission readiness.

## Story and research position

K3's 69 KDA layers process both visual embeddings and text; its 24 MLA layers retain a different attention history. KDA is shared with LLMs. We target image observation bursts and subsequent retained-state appends, rather than claiming a VLM-only equation. The native processor maps the tested image resolutions/aspects to 64–1024 visual tokens, and image count/request grouping determines independent state ownership.

The architecture mismatch is the operand-production boundary: channelwise weighting and persistent-state products must pass through BF16 conversion and VNNI pair layout before AMX multiplication. GPU chunk factorization, CPU recurrence and GPU canonical `[V,K]` state already exist. We join the reverse decay scan, conversion and pair interleaving directly into AMX operands. At 16/64 workers the same-AMX materialized/direct outgoing geometric means are **1.332× / 1.085×**. The corresponding complete-core orientation ratios are **0.972× / 0.926×**. This isolates a phase-specific redesign and retains the canonical-gather regressions.

Chorus supplies architectural characterization and custom attention/MoE/collective execution prior. InfAMAX's verified abstract identifies memory delivery/LFB pressure and NUMA coordination, with tile pipelining and adaptive prefetching. Those generic principles are credited, not claimed as new. InfAMAX full text remains unavailable after retries, so exact implementation overlap is unresolved. Intel's primary manual permits host/AMX interleaving and parallel AVX-512 resource use; our design concerns actual producer dependencies, not a universal prohibition on overlap. See [the architecture review](ARCHITECTURE.md).

CACPU evaluates causal softmax attention, not channelwise delta feedback. Its equation cannot directly execute KDA. Its packing, cache and scheduling principles remain relevant and can transfer. Likewise, GDN's scalar-decay Gram shortcut fails for unequal per-channel decays: basis keys would require one scalar to equal two distinct channel factors. This is an operator-assumption distinction, not proof that all prior architectural techniques are unusable.

The bounded literature/source review found no AMX-specific KDA execution design in the inspected bodies. We make no exhaustive absence or first-paper claim. FLA/FlashKDA chunking/rescaling and canonical state, CPU recurrence, Chorus/CACPU architecture methods, InfAMAX memory-delivery policies, SME layout policies, and DAMP precision/state techniques are credited. InfAMAX was screened by abstract only. See [the bounded literature review](LITERATURE.md) and the manuscript references.

## Implemented design

```mermaid
flowchart LR
  I[Images] --> P[Native processor and trained MoonViT]
  P --> V[Trained projector]
  V --> Q[Layer0 norm, QKV convolution and gates]
  Q --> C[SIMD coefficients and triangular solve]
  S[Indexed FP32 state pool] --> C
  C --> D[Delta rows and activated decay]
  D --> A[Direct BF16/VNNI operand construction]
  A --> M[AMX outgoing state update]
  M --> S
```

The C++ forward API updates live slots in place, returns a state alias, skips−1 slots with zero output, preserves unused slots, and rejects duplicate live slots before mutation. Empty streams and strided QKV are supported. Ownership across simultaneous invocations remains the caller's responsibility. The policy uses SIMD for length<=16 and canonical C32 AMX otherwise, frozen on separate design seeds.

The outgoing API receives normalized keys, actual delta rows and activated alpha. It computes `S_out = S_in * column_decay + Delta^T @ K_weighted` directly into `[V,K]`. Reverse weighting and BF16 pair interleaving avoid a live FP32 weighted matrix and FP32 state transpose. Delta columns are gathered into the A operand. Persistent state remains FP32. A common scratch allocation is still shared with the complete core; the implementation does not claim minimum allocated workspace or measured DRAM traffic.

The experimental SGLang adapter exercises the actual installed ordinary extend/decode wrapper. It supports raw safe/unbounded gates and beta sigmoid. It explicitly disables snapshot capability and rejects speculative/tracking requests before mutation. This is kernel-interface integration, not a full K3 HTTP server.

## Native result at the qualified resource budget

| Image case | Packed lengths | Best CPU ms | AMX C64 ms | Median ratio | Three-process range |
|---|---:|---:|---:|---:|---|
| chat_square | 256 | 0.944 | 0.655 | 1.441× | 1.437–1.490 |
| chat_document | 384 | 1.370 | 0.981 | 1.417× | 1.397–1.460 |
| large_observation | 1024 | 3.826 | 2.494 | 1.518× | 1.480–1.569 |
| panorama | 768 | 2.785 | 1.891 | 1.457× | 1.384–1.577 |
| two_images_one_request | 512 | 1.901 | 1.278 | 1.491× | 1.488–1.512 |
| ragged_batch | 64+384 | 2.749 | 1.870 | 1.412× | 1.402–1.517 |
| four_requests | 256+256+256+256 | 3.709 | 2.436 | 1.532× | 1.400–1.547 |

![Native speedups, all resource cells](../../reports/kda_system/native_speedup.png)

The strongest denominator includes tuned SIMD, the published portable recurrence, FP32 products, matrix-coefficient controls, and all relevant AMX-disabled BF16 variants. C16/32/64 are checked. CPU controls share indexed in-place state semantics; full-pool cloning is excluded from the main denominator.

The complete-core native range is **0.93--1.29×**, with geometric mean **1.140×**. There is no 30% complete-core claim. The headline stage uses C64 while the integrated policy uses C32 because larger chunks increase coefficient/solve cost; C64 complete-core variants are also measured. This prevents treating the isolated stage gain as the default serving gain.

All 40 synthetic and 14 native case/resource cells remain in the result tables, including short appends, smaller head groups, ragged batches, pool-capacity cells, and 64-worker regressions. A supplemental 1/4/16/32/64 sweep uses one fixed trained1024-token image trace with three processes per ISA and no candidate retuning.

## Correctness and trained evidence

The implementation passes155 independent mathematical-oracle checks and33 installed-wrapper/continuation/causality/rejection checks. Native first-attention output/state normalized RMS maxima are **0.266% / 0.143%**; after the trained output norm/gate/projection the maximum is **0.386%**.

Trained evidence uses the complete 27-layer vision tower and projector plus first-layer input norm, QKV projections, causal short convolution, safe gates, core and output projection. All vision/projector parameters load strictly from pinned selective tensors. The checkpoint's 128-entry A_log is narrowed to 96 as SGLang's actual loader specifies. Streams contain deterministic images and start with zero conv/recurrent prefixes. Other decoder layers, MLP/MoE, MLA, textual delimiters, output head, and answer generation are absent. Numerical agreement here is not task-level quality.

128K/256K operator histories with 512/1024 append and one-token streams pass. Maximum measured difference from the previously FP64-validated FP32 chunk control is **0.723%** normalized RMS. Replayed image activations and slow/mixed synthetic stress test state continuation; predetermined one-token inputs are not generated answers. The KDA state is 6 MiB per layer/request; full-model history and weights are not bounded by that result.

The direct 16-worker instrumented kernel spends approximately **74.5%** of its accounted worker time on weighting and operand packing. This is not a critical-path, utilization, or DRAM-traffic percentage. The materialized control's `brgemm` timing includes helper packing; phase boundaries are documented explicitly. Dense BF16 GEMM reaches **43.7TFLOP/s** with permitted cores in a separate single-process diagnostic. No H20/GPU comparison is measured.

## Tensor-parallel deployment setting

Chorus §4.3 motivates distributed TP to aggregate single-layer bandwidth and compute while bounding serial/collective costs. We adopt TP as a deployment setting, not a new partitioning or communication algorithm. Plain SGLang attention TP shards the96 KDA heads: TP1/2/4/8 yields96/48/24/12 heads per rank and6/3/1.5/0.75MiB active FP32 state per layer/request/rank. KDA needs no collective inside its head-local recurrence; the row output projection is summed at the attention boundary.

The new [TP design](TP_DESIGN.md) and [TP results](../../reports/kda_system/tp/RESULTS.md) include **36 trial groups / 108 rank processes**. Three trained image cases recapture the output gate and match QKV/gates bitwise to the original traces. Per-rank kernel and installed-wrapper outputs/state, chunk-boundary continuation and the trained norm/gate/row projection plus BF16 AllReduce are validated. Two B1/B4 one-token cases replay predetermined activations after retained state; they are not generated tokens.

![TP kernel and projected-core ablations](../../reports/kda_system/tp/tp_characterization.png)

Fixed-total64 trials use TP1/2/4/8 with64/32/16/8 workers/rank. Fixed16-per-rank trials use TP1/2/4 and16/32/64 aggregate workers. Both run on the current single socket with disjoint rank affinity and Gloo loopback. They test local heads and communication exposure, without adding node bandwidth. Outgoing and projected-core boundaries are reported separately with negative cases. The projected boundary excludes input projection/convolution, MLA/MoE and full serving. Isolated AllReduce times are not additive critical-path shares.

Real multi-node SLO verification still requires actual nodes/network, a full pinned VLM, per-node memory/weight residency, supported128K/256K contexts, generated512/1024 outputs, task quality, TTFT/TPOT tails and SLO-attaining goodput. Local kernel times cannot be divided by TP width or multiplied by layer count to establish these. Chorus's75ms target is a prior reference, not a measured K3 result.

## Reproducibility and remaining evidence

All programs, builds, subgraph inference, downloads, plots, and TeX run inside Docker. Host use is Docker orchestration/environment inspection. CPU affinity 32–95 and 64 GiB are recorded; affinity does not reserve cores, and no host isolation/frequency changes are made. Each primary condition has three sequential processes per ISA, seven randomized windows, identical state reset outside each timed call, and numerical checks before timing.

Exact commits, model revision, image/config digests, selected-weight byte ranges/hashes, retries/mirrors, package versions, source/binary receipts, native input images, raw windows, and emitted AMX/AVX512 instructions are retained. The CPU baseline is Apache-2.0; its LICENSE/NOTICE are included. One incorrect MIT attribution comment was corrected after measurement, with an exact comment-only source-equivalence receipt. No executable code, compiled binary, candidate parameters, or timing values changed.

The remaining scientific gates are full/multi-layer trained activations or a complete VLM, GPU BF16-normalization contract comparison, diverse task quality, independent hardware, full scheduler/snapshot support if claimed, and request-level latency/throughput/memory SLO. The current draft makes none of those unmeasured claims. The user's >=1.30× single-kernel performance gate is met in a current trained VLM subgraph regime.
