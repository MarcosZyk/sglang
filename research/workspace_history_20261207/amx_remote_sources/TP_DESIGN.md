## Primary balanced-core revision

The primary resource/workload specification is now [BALANCED_DESIGN.md](BALANCED_DESIGN.md): local heads 12/24/48/96, balanced physical cores 32/48/64/80/96, and genuine trained complete-layer experiments. The earlier 16-worker/TP descriptions below are historical supplemental evidence with different affinity/runtime. Use [the current reproduction workflow](BALANCED_REPRODUCE.md); the old single-container all phase is disabled because the two affinity settings differ. See [current results](REPORT.md).

# Tensor parallelism as a deployment setting for AMX KDA

Large-model serving must provision weight capacity, sustained memory bandwidth, compute and communication together. Chorus §3.3 and §4.3 supplies direct evidence that distributed TP can reduce single-token AMX latency by sharding a layer across nodes, while serial work and collectives bound useful width. We adopt **TP as a deployment setting**, not a new contribution in itself. Our specific question is whether a channelwise KDA operand producer remains useful when TP reduces each rank's local heads and adds an output reduction to the critical path.

Chorus keeps prefill and short decode on GPUs and uses distributed AMX for selected long decode. Our image-burst study examines an additional operator/workload boundary; it does not reproduce Chorus's router or establish that CPU prefill should replace its GPU path. A large total parameter count determines substantial residency requirements, whereas activated parameters and token shape determine compute and traffic. TP does not guarantee an SLO simply because the weights can be split.

## SGLang contract and partitioning

The inspected installed SGLang 0.5.22 `kimi_k3.py` uses `attn_tp_size`, which can differ from global TP under DP attention. Our experiment uses plain attention TP, with `attn_tp_size == tp_size`; it does not test DP-attention reordering, context parallelism, pipeline parallelism or expert parallelism.

The source gives the relevant contract:

- Lines 1524–1537 require heads divisible by attention TP and compute local heads.
- Head-coupled QKV, write gates, gate parameters and convolution channels are partitioned with the attention group. Some low-rank input projections are replicated.
- Lines 1727–1748 narrow checkpoint A_log to active heads and then select the rank shard.
- Lines 1752–1766 apply a per-head gated output RMSNorm and a row-parallel output projection. `reduce_results=False` leaves the final attention sum to the stage boundary.
- Lines 1776–1788 pass local head counts and local recurrent parameters to the attention operator.
- Lines 2119–2139 obtain local core output, apply the output gate/norm and return the partial output projection. A fused reduction can instead hand off a caller-owned partial buffer.

The exact source copies and hashes are under [source_review.json](../../reports/kda_system/tp/source_review.json). Our process-local ordinary KDA wrapper is exercised on each head shard. The output projection/reduction is an explicit PyTorch/Gloo reconstruction of the inspected mathematical contract, not execution of the complete SGLang stage-boundary machinery.

| Attention TP | Heads/rank | Active FP32 state per layer/request | Logical local BF16 o_proj weight |
|---:|---:|---:|---:|
| 1 | 96 | 6 MiB | 168 MiB |
| 2 | 48 | 3 MiB | 84 MiB |
| 4 | 24 | 1.5 MiB | 42 MiB |
| 8 | 12 | 0.75 MiB | 21 MiB |

The head dimension remains 128. TP changes the number of independent sequence/head tasks, not the matrix dimensions of one head's state update. Each rank owns its local `[slot,H/P,V,K]` state and produces its own weighted-key and delta operands. No inter-rank reduction is needed inside this KDA recurrence. Output projection computes a local contribution and the attention boundary sums hidden states across ranks. Generic head partitioning and row-parallel linear layers are existing techniques.

The rank-local outgoing algorithm is unchanged: reverse channelwise decay, BF16 conversion and VNNI pair interleaving directly produce AMX operands, followed by accumulation into the local FP32 state. The fixed ordinary policy still selects SIMD for stream lengths <=16 and C32 otherwise. The isolated outgoing headline remains C64. We have not tuned a separate chunk policy per TP degree.

## Architecture questions that TP exposes

1. **Local task supply.** At TP8, one request has only 12 head tasks per rank. If a rank has 16 or more workers, a short invocation cannot occupy every worker. Batch grouping, per-rank workers and preparation overhead matter; more nodes do not imply every local kernel scales proportionally.
2. **Packing and state.** Per-head tile shapes and the producer format stay the same. Rank state is smaller, but conversion/packing still precedes matrix consumption. Canonical state and head partitioning remain inherited; the KDA-specific direct producer carries the implementation claim.
3. **Collective exposure.** KDA state is local, but row output sums are on the attention path. With hidden size 7168, BF16 payload is `2*T*7168` bytes: 14 KiB for one token, 56 KiB for B4 decode, 3.5 MiB for a 256-token observation and 14 MiB for 1024 tokens. Message sizes describe buffers, not link traffic; collective algorithms can transfer more than one payload.
4. **Different production regimes.** Brief image chat and screenshot/document observations create large messages during appends. Agent continuation typically has small decode messages after image/context ingestion, but the MLA layers retain growing history. Fixed KDA state does not establish fixed full-model latency or memory at 128K/256K.
5. **Usable TP width.** More nodes aggregate independent memory channels, but replicated work, rank imbalance and AllReduce can erase the latency benefit. Communication fusion/pipelining and bounded TP width are already discussed by Chorus/InfAMAX; our present work does not claim them as new.

For a real distributed attention layer, a useful accounting is

```text
T_layer(P) = max_rank(input projection + convolution + local KDA + output projection
                    + exposed collective wait + local framework work)
             + remaining stage-boundary work
```

The terms must be measured in the actual execution rather than estimated by adding unrelated microbenchmarks. A simplified Amdahl model can motivate bounded P, but it cannot establish full-model TPOT by dividing a single-node kernel time by P or multiplying first-layer times by the layer count.

## Implemented proof of concept

[tp_capture.py](tp_capture.py) re-evaluates the complete trained K3 vision tower/projector on three existing native workloads: square chat (256 tokens), large observation (1024) and ragged requests (64+384). It captures the trained first-layer output gate and checks Q/K/V, forget gate and beta **bitwise** against existing native traces. The original traces and earlier benchmarks are unchanged.

[tp_worker.py](tp_worker.py) launches independent ranks with disjoint CPU affinity sets. Each rank receives a contiguous head shard, exercises the unchanged kernel and actual ordinary SGLang wrapper, then applies trained per-head output norm/gate, its o_proj input-column shard and BF16 AllReduce. State and local output are compared to the independent FP64 native oracle. The reduced projection is compared to an unsharded projection of that oracle using the declared BF16 output contract. Two additional B1/B4 cases replay predetermined one-token image activations after retained state; a short independent FP64 recurrence supplies their reference. These are continuation checks, not generated answers.

Numerical coverage includes every tested formulation and chunk, all rank shards, unused slots, collective exact-sum checks, installed wrapper output and a cut at token 17 inside a chunk for one-stream image cases. BF16 distributed reduction changes rounding; normalized errors and maxima are retained rather than claiming bitwise output identity across TP widths.

The timed boundaries are separate:

| Boundary | Included | Excluded |
|---|---|---|
| Outgoing stage | Decay weighting, conversion/packing, state decay and update | Delta solve, core output, normalization upstream, all projection/communication |
| Complete core | Existing declared KDA core boundary | Input projection/convolution, output norm/gate/projection and AllReduce |
| Projected core | Core + trained output norm/gate + row-sharded BF16 output projection + BF16 AllReduce | Vision, input projection/convolution, MLA, MLP/MoE, scheduler and full model |
| Isolated collective | BF16 hidden-buffer AllReduce | Core/projections and serving; this timing is not an additive communication share |

We preserve the fixed C64 candidate and compare the outgoing stage with fixed-C64 and best-of-C16/32/64 materialized AMX controls, SIMD, FP32 and ISA-capped BF16 candidates. The projected-core control set uses fixed C32 or SIMD and is explicitly narrower than the original exhaustive core matrix. It is not the strongest imaginable CPU baseline.

Each configuration uses three processes per ISA and seven randomized timing windows per variant. State reset and synchronization are outside timing. A window records every rank's duration; its statistic is the maximum rank duration. The same randomized order is used by all ranks. Rank durations, medians and process ranges are retained. This synchronized diagnostic does not provide p95 request latency or full serving throughput.

## Current hardware scope

All execution runs in `amx-explore` Docker with the existing 32–95 CPU set, 64 GiB memory limit and unchanged host settings. Gloo is available; this build has no UCC/MPI backend. Gloo binds explicitly to `lo`, so communication is loopback on this host. Rank workers use disjoint subsets of the allowed cores; Gloo progress threads share their rank's affinity.

Two controlled resource views are included:

- **Fixed aggregate 64 workers:** TP1/2/4/8 uses 64/32/16/8 workers per rank. This tests partition overhead at equal total worker allocation.
- **Fixed 16 workers per rank:** TP1/2/4 uses 16/32/64 total workers. This tests local shape changes as the allocated CPU budget grows. It still shares one socket's memory controllers.

Neither view reproduces additional node bandwidth, capacity, NUMA or RDMA. The harness holds full traces for validation and rank 0 retains unsharded projection weights for its oracle. Therefore the table of local state/weight sizes is a logical sharding calculation, not a measured minimum resident-memory result.

Measured results and source hashes are in [TP results](../../reports/kda_system/tp/RESULTS.md) and [summary.json](../../reports/kda_system/tp/summary.json). A loss under a TP setting limits the claim; it should not be excluded merely because the original 16-worker unsharded kernel crossed 1.30×.

## Result and supported inference

The completed campaign has 36 trial groups, 108 rank processes, 71,820 rank timing observations and 28,872 numerical/protocol/timing checks. The maximum normalized RMS is 0.355% for local output, 0.205% for state and 0.535% after distributed projection. All numerical gates pass.

Across three trained image cases, outgoing/CPU geometric means at TP2/TP4 with16 workers/rank and TP8 with8 workers/rank are1.311×/1.299×/1.376×. TP4's1.299× is below the1.30× threshold; rounding must not turn it into a passing claim. Against the best tested materialized AMX chunk, multi-rank means are1.182–1.270×. With trained output projection and BF16 AllReduce included, same-AMX projected-core means are0.974–1.000×, retaining regressions. The separate original seven-image16-worker claim is not recomputed from these three-image synchronized trials.

This supports head-TP compatibility and a qualified local producer improvement, while delimiting transfer across the output boundary. It does not show that TP improves the relative fusion gain, that every TP case crosses30%, or that the full layer/model is faster. The fixed-total64 unsharded stage also loses to a better materialized chunk (ratio0.834×), showing why chunk/resource controls matter. True multi-node bandwidth and network latency can change these outcomes; Gloo loopback is not evidence that RDMA TP cannot meet an SLO.

## Required real multi-node campaign

Real AMX nodes and their container/cluster entry points have not yet been provided. Once available, the remaining campaign should use the following design without changing the scientific denominator:

| Dimension | Required settings/evidence |
|---|---|
| Nodes/TP | 1/2/4/8 when feasible; fixed cores and memory per node; exact CPU, memory channels, socket topology and affinity |
| Transport | Actual link and topology, RDMA/UCC/UCX versions if used; backend and collective algorithm; intra-node control retained separately |
| Model | Pinned complete current VLM and exact precision/weight residency; verify global/attention TP and MLA/MoE/EP layouts |
| Image online workload | Image-involved chat, resolution/aspect/image-count/batch/concurrency sweeps; actual tokenizer/processor counts; appends and generated outputs |
| Agent workload | Real 128K/256K supported contexts, mixed image histories, 512/1024 generated output lengths; separate image ingestion and continuation metrics |
| Comparators | Best feasible SGLang CPU path, unchanged kernels, direct operands, same-ISA materialization, capped ISA and communication policy ablations |
| Measurements | p50/p95/p99 TTFT/TPOT, image ingestion latency, SLO-attaining goodput, peak per-node memory, rank imbalance, collective critical-path time and numerical/task quality |
| SLO selection | Declare targets before outcome inspection; Chorus's 75 ms is a reference point, not evidence that K3 meets it; report attainable region rather than assuming it |
| Mechanism | PMU/cache/LFB/traffic counters where permitted, packing phase timings and topology sensitivity; no causal hardware diagnosis from timing alone |
| Accuracy | Full-model task/answer quality across TP widths and exact precision contracts; first-layer agreement is insufficient |

For a fixed node pool, compare TP/DP layouts by SLO-feasible aggregate goodput, as Chorus does. The potentially distinctive result is that a KDA-specific AMX operand redesign creates latency headroom **within** a TP deployment and under specified image shapes. TP width selection itself and communication pipelines must remain credited prior unless a separate new mechanism and evidence are developed.

## Reproduction

Use a fresh artifact work copy in Docker; these commands overwrite only the TP output directory:

```sh
docker exec -w /workspace amx-explore python research/kda_system/tp_capture.py
docker exec -w /workspace amx-explore python research/kda_system/tp_run.py --collect-source
docker exec -w /workspace amx-explore python research/kda_system/tp_run.py
docker exec -w /workspace amx-explore python research/kda_system/tp_summarize.py
```

Full checkpoint weights, complete model serving, multi-node hosts, RDMA and production SLO remain additional evidence gates. Existing single-kernel results and their original scope remain valid independently of this TP extension.
