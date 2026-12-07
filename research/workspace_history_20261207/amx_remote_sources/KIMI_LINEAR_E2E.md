# Kimi Linear 48B-A3B: complete AMX CPU serving and text applicability

The complete trained `moonshotai/Kimi-Linear-48B-A3B-Instruct` checkpoint runs in SGLang on CPU with the experimental KDA bridge. This is a 27-layer/256-expert model, not the random four-layer integration fixture. The installed SGLang release requires process-local CPU compatibility for KDA, FP32 depthwise convolution weights, and sigmoid-gated RMSNorm. Dense projections, MoE execution, and MLA use the existing CPU/AMX paths.

Pinned model revision: `e1df551a447157d4658b573f9a695d57658590e9`. All 20 BF16 safetensors shards passed upstream LFS SHA256 checks; weight bytes: 98,248,224,120 (91.50 GiB).

## Full-model feasibility

These are single-run feasibility checks, not a load test or proof of an SLO. Latencies include the full trained model, scheduling, and HTTP streaming. The fixed-output requests force continuation after EOS to make output lengths explicit; their continuation text is not an accuracy result. One-time trace serialization is included in the corresponding request TTFT, so those measurements are diagnostic.

| Input tokens | Output tokens | Batch | TTFT (s) | TPOT (ms) | E2E (s) |
|---:|---:|---:|---:|---:|---:|
| 1024 | 32 | 1 | 3.263 | 58.13 | 5.065 |
| 4096 | 32 | 1 | 10.889 | 88.14 | 13.621 |
| 16384 | 32 | 1 | 46.369 | 60.27 | 48.238 |
| 131072 | 512 | 1 | 493.791 | 120.44 | 555.338 |
| 1024 per request | 32 per request | 2 | — | — | 8.108 |

Current container memory: 124.21 GiB; observed cgroup peak: 125.45 GiB; configured limit: 160 GiB. Serving uses 64 physical-core IDs with domain counts 22/21/21. The host also runs other workloads; affinity is not isolation.

Simple chat responses (sanity checks, not an accuracy suite):

- arithmetic: "42"
  TTFT 0.280 s; total 0.330 s.
- amx_chinese: "AMX 对矩阵乘法的作用：它通过将矩阵乘法中的乘法运算转化为加法运算，从而简化矩阵乘法的的计算过程。"
  TTFT 0.178 s; total 2.541 s.
  This response is factually wrong: AMX accelerates matrix multiply-accumulate; it does not turn multiplication into addition. This is a factual failure and is not evidence of preserved accuracy.

Additional ordinary requests after the 128K run returned `56` for 7×8 and `24` for 120÷5. The controlled Chinese summary retained the supplied places and days. These checks confirm basic responses; they do not establish model accuracy or equivalence to GPU outputs.

- multiplication: "56"; supplied-fact check: pass; total 0.281 s.
- division: "24"; supplied-fact check: pass; total 0.277 s.
- chinese_summary: "小李周一在北京参加会议，周二乘火车前往上海。"; supplied-fact check: pass; total 1.382 s.

## Pure-text KDA core comparison

The same frozen C32/mode7 policy is used for both variants. The baseline is the earlier AMX complete KDA core, and the optimized variant uses the new preparation/packing path (tune 7). Each trace contains actual activations from the first KDA layer of a full trained-model text request. Both variants are checked for finite outputs/states and normalized RMS error below 2%. Each fresh process uses nine randomized paired timing windows, with canonical state reset outside the timer. The table reports the process with the median paired speedup and its baseline/optimized latencies, so each displayed ratio corresponds to its latency pair. All per-process ratios and raw latency pairs are retained in `summary.json`. Shared-host variation and observed regressions remain part of the evidence.

| Cores | Sequence lengths | Heads | Baseline (ms) | Optimized (ms) | Speedup |
|---:|---|---:|---:|---:|---:|
| 32 | [1024] | 32 | 13.494 | 13.336 | 1.012× |
| 32 | [1024, 1024] | 32 | 25.823 | 23.031 | 1.121× |
| 32 | [4096] | 32 | 47.642 | 45.463 | 1.048× |
| 48 | [1024] | 32 | 13.289 | 12.494 | 1.064× |
| 48 | [1024, 1024] | 32 | 25.737 | 23.331 | 1.103× |
| 48 | [4096] | 32 | 53.865 | 47.876 | 1.125× |
| 64 | [1024] | 32 | 13.853 | 13.734 | 1.009× |
| 64 | [1024, 1024] | 32 | 20.510 | 20.011 | 1.025× |
| 64 | [4096] | 32 | 63.857 | 53.646 | 1.190× |
| 80 | [1024] | 32 | 13.876 | 12.690 | 1.093× |
| 80 | [1024, 1024] | 32 | 20.010 | 16.984 | 1.178× |
| 80 | [4096] | 32 | 70.991 | 76.650 | 0.926× |
| 96 | [1024] | 32 | 17.264 | 14.765 | 1.169× |
| 96 | [1024, 1024] | 32 | 14.666 | 10.940 | 1.341× |
| 96 | [4096] | 32 | 77.490 | 76.984 | 1.007× |

KDA operates on Q/K/V and channel gates; neither the mathematical update nor this implementation checks whether tokens came from text or images. Text applicability follows from operator semantics and is exercised here on trained pure-text requests. A universal speedup does not follow: native head count, batch geometry, token/chunk size, thread count and the fraction of total model time spent in KDA all matter. Decode already dispatches short token sequences to SIMD, so prefill improvements do not automatically imply faster TPOT.

The 96-core, two-request 1K case has a median paired speedup of 1.341× (about 25.4% less kernel latency), with three process ratios of 1.119×, 1.341× and 1.702×. This is not a stable gain of at least 30% in every repetition. The 80-core 4K case regresses, and the 96-core 4K case is nearly unchanged. These native-H32 measurements motivate further work on preparation overhead and scaling; they do not establish a full-model acceleration.

For this model, 20 FP32 KDA states occupy approximately 40 MiB per request. Seven MLA layers retain a compressed 576-element BF16 KV representation, approximately 0.984/1.969 GiB at 128K/256K. The 128K run is measured above; 256K remains a memory estimate and was not tested. The observed 128K cold TTFT of approximately 8.2 minutes does not establish a low-latency agent-serving SLO.

## Reproduction and evidence

- Container: `amx-kimi-linear`; local endpoint: `http://127.0.0.1:30180`.
- Environment and image/source provenance: `reports/kimi_linear_e2e/environment.json`.
- Full checkpoint receipt: `reports/kimi_linear_e2e/model_receipt.json`.
- Exact launch and bridge hashes: `reports/kimi_linear_e2e/full_launch_optimized.json`.
- Model responses, SSE events and raw times: `reports/kimi_linear_e2e/text_e2e_initial.json`, `text_e2e_batch.json`, `text_e2e_long128k.json`.
- Additional controlled short-text responses: `reports/kimi_linear_e2e/text_sanity.json`.
- Raw paired core windows and verified affinities: `reports/kimi_linear_e2e/text_core_c*_r*.json`.
- Prefix-state snapshots, speculative verification and prefix-state reuse are not supported by this bridge; launch disables those paths.
- Original serving playground `amx-sglang` is unchanged.

All downloads, builds, checks, serving, and analysis programs ran inside Docker. No host CPU or kernel settings were changed.
