# VLM production traces for AMX KDA workload validation

The primary public source is **ServeGen**: a 2025 preprint and NSDI 2026 work whose `mm-image` workload is explicitly **Qwen2.5-VL-72B** (Table 1, arXiv:2505.09999v3). The paper analyzes approximately 28 million image/text requests over one month and explicitly reports text-heavy, image-heavy and intermediate mixtures (§4.2, Figure 9). This gives production evidence for the three requested workload classes. The public release supplies per-client distributions and fitted arrivals rather than original individual requests or raw images/prompts.

## Sources and date audit

| Source | Dates and provenance | Public fields | Role and limit |
|---|---|---|---|
| [ServeGen](https://github.com/alibaba/ServeGen), [paper](https://arxiv.org/abs/2505.09999) | 2025 preprint; NSDI 2026; Qwen2.5-VL-72B (2025 model). Exact collection dates are unspecified in the inspected body; public times are shifted. | Text tokens, per-image token distribution, image count, output tokens, per-client rate/CV/Gamma or Weibull arrival fits. | Primary source for all three classes. Generated workload is production-derived, not an original request trace. No prompt/pixels or full original joint distribution. |
| [Azure LMM / ModServe](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLMMInferenceDataset2025.md) | SoCC 2025; **collected Oct. 15–22, 2024**. | Original invocation time, number of images, total context tokens (text + image), generated text tokens. | Independent request-level structural trace. Its year label must not be interpreted as 2025 collection. Image/text token ratio and resolution are unavailable. |
| [AgentNet / OpenCUA](https://huggingface.co/datasets/xlangai/AgentNet), [paper](https://arxiv.org/abs/2508.09123) | 2025 release; human computer-use recordings, with synthesized observation/thought/action text. Some task IDs indicate earlier collection. | Screenshots, ordered action history, task instructions, synthesized reasoning; metadata includes platforms and many resolutions. | Agent workload proxy and prompt reconstruction, **not production VLM request telemetry**. Reconstruct the actual history-window policy and exclude future observations/reflections from prompts. |
| [VisionArena-Chat](https://huggingface.co/datasets/lmarena-ai/VisionArena-Chat) | Repository created Jan. 2025; card explicitly says conversations collected **Feb.–Sep. 2024**; paper is arXiv:2412.08687. | Real anonymized user image/chat payloads, model identity, turns, time. | Useful supplementary content source; does not satisfy a strict post-2025-collection filter. The card says single-image conversations. |

All listed facts were read from official pinned repositories/cards or paper bodies. This audit found no public source that simultaneously provides post-2025 raw production KDA-VLM conversations, pixels, session history and arrival times. ServeGen meets the modern-model and production-characterization requirements, with the release boundary above.

## Downloaded and checked

- ServeGen revision `d70c8b2d5bc45f4b60a146fbc43dc5523f871c8b`: all 79 selected upstream files passed Git blob checks; retained SHA256 receipts include every download and retry.
- Azure compressed request trace: 1,000,000 rows. `500,000` have no images. The schema does not allow recovering the original image fraction.
- AgentNet metadata: 22,532 tasks and 423,211 steps, maximum 131 steps per task. Resolution is available for 17,532 tasks; 5,000 lack it in the metadata. Full screenshot archives have not been downloaded.
- ServeGen and GitHub API source bytes are retained; Hugging Face requests use `hf-mirror.com` as recorded. All downloads, analysis and kernel programs run inside Docker. Host CPU/kernel settings and the existing serving containers remain unchanged.
- Exact commits, image/runtime versions and CPU cgroup snapshot: `reports/vlm_production_traces/source_commits.json` and `runtime_environment.json`. The pilot calls compiled Torch operators directly; the complete SGLang services run in the preserved serving containers.

## Three reproducible classes

Let T be the number of text tokens and I the sum of all image tokens in a request. Define ρ = I/(T+I). Require at least one image and I>0 for each of the three image-involved classes. Text heavy has ρ≤0.2; image heavy has ρ≥0.8; mixed has 0.2<ρ<0.8. These are declared analysis thresholds, not labels furnished by the production system. Pure text requests are kept as a separate control.

The unchanged upstream generator at the pinned revision, seed `20261106`, one day and target aggregate rate 1 request/s produces **85,205 reconstructed requests**. The target rate is a diagnostic scale, not the production QPS. Counts and CDFs below describe that reconstruction, not population estimates from the original 28 million requests. The upstream per-field sampling imposes correlations that cannot establish the original full joint distribution.

| Generated class | Count | Input p50 / p90 / p99 | Output p50 / p90 / p99 |
|---|---:|---:|---:|
| Text heavy | 11,312 | 1405 / 2369 / 3153 | 149 / 270 / 404 |
| Image heavy | 35,605 | 1266 / 1352 / 2776 | 37 / 157 / 298 |
| Mixed | 37,847 | 1554 / 3937 / 9092 | 164 / 336 / 717 |

![Generated workload composition and length CDFs](../../reports/vlm_production_traces/servegen_workload_coverage.png)

**This public subset does not cover 128K–256K text.** The entire released text-token support ends at 4,242 tokens. The generated sample has longer total inputs from multiple images, but that does not replace long-text evidence. Native long agent histories require an additional source; deliberately extending contexts must be labelled controlled stress, not observed production traffic.

## Frozen pilot requests

Before timing, select the generated request closest to each class’s input-length p50/p90/p99. Retain its image count, per-image lengths, text/output lengths and request ID. No timing-guided selection, trimming, rounding to tile multiples or class balancing is applied.

| Case | Text tokens | Image tokens | Images | Total input | Output tokens |
|---|---:|---:|---:|---:|---:|
| text_heavy_p50 | 1399 | 6 | 1 | 1405 | 157 |
| text_heavy_p90 | 2347 | 22 | 4 | 2369 | 308 |
| text_heavy_p99 | 2549 | 604 | 4 | 3153 | 359 |
| image_heavy_p50 | 135 | 1131 | 1 | 1266 | 2 |
| image_heavy_p90 | 127 | 1225 | 1 | 1352 | 196 |
| image_heavy_p99 | 70 | 2706 | 3 | 2776 | 115 |
| mixed_p50 | 474 | 1080 | 3 | 1554 | 229 |
| mixed_p90 | 2332 | 1605 | 4 | 3937 | 315 |
| mixed_p99 | 3105 | 6001 | 10 | 9106 | 597 |

## What has been verified

The operator pilot replays these nine total-input geometries with H=96, D=128, batch=1 on our compiled AMX KDA core and outgoing-state kernels. **Activations are synthetic**; they are not captured from the original Qwen2.5-VL or from a trained K3 prompt. BF16 QKV and FP32 gates/state are seeded identically across resources. The optimized complete core is checked against the independently validated earlier AMX core over the entire sequence and against an independent FP64 prefix recurrence. Both outgoing variants and the stronger generic-lean control are checked against an independent block affine state update over the full sequence. Finite outputs/states, <2% normalized RMS error and an untouched spare state slot pass.

Seven randomized timing windows per case are single-process diagnostics. Affinity is balanced across user-supplied physical domains; LD_PRELOAD is cleared, state resets are outside timing, and the CPU cgroup has no quota/throttling in the inspected snapshot. **Short-call windows have substantial variation**, so no stable speedup or serving-SLO claim is inferred. Raw windows and absolute medians are retained instead of selecting only favorable ratios.

### Complete-core absolute latency (diagnostic)

| Cores | Case | Earlier AMX core (ms) | Optimized core (ms) |
|---:|---|---:|---:|
| 32 | text_heavy_p50 | 70.998 | 64.174 |
| 32 | text_heavy_p90 | 129.292 | 129.039 |
| 32 | text_heavy_p99 | 180.497 | 156.607 |
| 32 | image_heavy_p50 | 30.784 | 28.486 |
| 32 | image_heavy_p90 | 33.917 | 33.527 |
| 32 | image_heavy_p99 | 102.272 | 81.036 |
| 32 | mixed_p50 | 36.051 | 37.228 |
| 32 | mixed_p90 | 139.540 | 135.672 |
| 32 | mixed_p99 | 264.268 | 256.252 |
| 64 | text_heavy_p50 | 67.877 | 54.755 |
| 64 | text_heavy_p90 | 118.399 | 105.743 |
| 64 | text_heavy_p99 | 154.066 | 140.837 |
| 64 | image_heavy_p50 | 33.530 | 30.601 |
| 64 | image_heavy_p90 | 35.377 | 34.788 |
| 64 | image_heavy_p99 | 83.392 | 60.383 |
| 64 | mixed_p50 | 75.997 | 77.003 |
| 64 | mixed_p90 | 104.729 | 110.766 |
| 64 | mixed_p99 | 301.621 | 290.908 |

### Outgoing-state absolute latency (diagnostic)

All three use C64/V128 and AMX. Flags17 explicitly materializes weighted keys; flags16 is the stronger generic-lean direct-packing/gather control; flags28 uses paired reverse scanning and blocked delta transpose. Thus flags16 must not be called a GPU/materialized implementation. A best-of-grid baseline and three fresh-process confirmations remain necessary before promoting a performance claim.

| Cores | Case | Materialized (ms) | Generic lean (ms) | Paired/block (ms) |
|---:|---|---:|---:|---:|
| 32 | text_heavy_p50 | 12.231 | 12.007 | 1.544 |
| 32 | text_heavy_p90 | 20.015 | 22.061 | 13.243 |
| 32 | text_heavy_p99 | 25.735 | 22.013 | 21.003 |
| 32 | image_heavy_p50 | 10.172 | 10.004 | 9.998 |
| 32 | image_heavy_p90 | 10.004 | 10.002 | 9.000 |
| 32 | image_heavy_p99 | 22.939 | 21.994 | 13.529 |
| 32 | mixed_p50 | 12.007 | 11.002 | 9.995 |
| 32 | mixed_p90 | 26.592 | 27.013 | 24.006 |
| 32 | mixed_p99 | 75.408 | 55.675 | 31.088 |
| 64 | text_heavy_p50 | 1.845 | 1.894 | 1.189 |
| 64 | text_heavy_p90 | 11.100 | 10.271 | 12.856 |
| 64 | text_heavy_p99 | 19.010 | 21.284 | 12.005 |
| 64 | image_heavy_p50 | 9.906 | 8.958 | 1.287 |
| 64 | image_heavy_p90 | 10.001 | 1.761 | 1.463 |
| 64 | image_heavy_p99 | 14.366 | 17.277 | 12.121 |
| 64 | mixed_p50 | 10.006 | 10.008 | 8.881 |
| 64 | mixed_p90 | 25.008 | 25.310 | 16.862 |
| 64 | mixed_p99 | 51.147 | 51.859 | 27.999 |

## Evaluation boundary and next experiments

Qwen2.5-VL uses softmax attention and does not contain KDA. It supplies a production workload distribution; it is not a model accelerated by this kernel. K3 supplies a modern KDA-VLM architecture. A faithful trained-model replay must tokenize the original messages, run its own image processor, preserve image/text interleaving and capture that model’s QKV/gates. Image token counts from Qwen2.5-VL cannot be transferred unchanged to K3 when making model-level claims. The current pilot deliberately establishes workload-shape coverage only.

For the paper, keep two experiments distinct: (1) operator replay across (T,I,B,H,C,P), independent of semantic modality; (2) trained full-layer/model inference, including actual image encoding, comparing absolute TTFT/TPOT and stage latency under mixed arrivals. Sweep balanced 32/48/64/80/96 physical cores, head counts, ragged batches and hot/cold prefixes, using three fresh processes and randomized repeated-call windows. Test threshold sensitivity (10/90, 20/80, 30/70) without retuning the kernel on evaluation requests. Arrival-rate scaling must preserve the chosen client composition, and batching must come from the scheduler rather than treating a dataset row’s image count as request batch size.

A same-length control should hold T+I, head count, batch, gates and initial state fixed while varying the workload label. KDA’s core consumes token activations and does not branch on image/text provenance, so a modality-only speedup difference is not predicted at that boundary. Differences in complete request latency arise from vision encoding, produced sequence geometry, prompt history and the KDA share of model time. This prevents crediting vision encoding or different request lengths to the KDA redesign.

The existing 48B-A3B service is a text model and cannot directly receive images. Neither this study nor its image-token manifest establishes a full-model VLM end-to-end speedup, multimodal production SLO or output-quality result.

## Reproduce

Inside the existing `amx-explore` container with the workspace at `/workspace`:
```sh
LD_PRELOAD= python research/kda_system/vlm_trace_fetch.py
LD_PRELOAD= python research/kda_system/vlm_trace_prepare.py
LD_PRELOAD= python research/kda_system/vlm_trace_pilot_worker.py --cores 32 --rep 0
LD_PRELOAD= python research/kda_system/vlm_trace_pilot_worker.py --cores 64 --rep 0
uv pip install --target /workspace/.cache/vlm_trace_plot_packages --index-url https://mirrors.aliyun.com/pypi/simple matplotlib==3.10.7
LD_PRELOAD= PYTHONPATH=/workspace/.cache/vlm_trace_plot_packages python research/kda_system/vlm_trace_report.py
```

Large raw content is kept out of the existing paper artifact. The retained trace directory contains source receipts, source cards/paper excerpts, original Azure compressed data, AgentNet metadata, generated ServeGen requests, class statistics, the frozen pilot plan and every diagnostic timing window. This task does not rebuild or change `paper/main.pdf`.
