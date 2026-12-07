# Historical short-convolution campaign for Kimi KDA on AMX CPU

> Scope update (2026-11-27): Short convolution is an efficient CPU baseline and engineering implementation, not an academic contribution. The final layout-aware implementation and its current evidence are documented in `../short_conv_support_20261127/ENGINEERING.md`. The paper section and PDF mentioned below describe the earlier working manuscript; the current manuscript excludes the convolution optimization report.

## Architecture and scope

| Trained model | Convolution window | Calls per KDA layer | Channels per call | Observed prefill input stride | Recurrent convolution state |
|---|---:|---:|---:|---:|---|
| Kimi-Linear-48B-A3B-Instruct | 4 tokens | 1 packed QKV call | 12,288 | 12,576 for 12,288 channels | BF16 |
| moonshotai/Kimi-K3, decoder layer0 | 4 tokens | 3 separate Q/K/V calls | 12,288 each | 12,288 | FP32 in the trained-layer replay |

Both checkpoint configurations specify `short_conv_kernel_size=4`. The different call structure and A3B's AMX projection output padding are the relevant runtime differences here. A3B's 288-element per-token padding was observed in the trained serving smoke; the direct operator reads it in place and returns a packed tensor with the reference output layout for ordinary prefill lengths. The K3 evidence is trained decoder layer0, not a full K3 serving run.

## Hardware rationale and cost model

A four-tap depthwise convolution has only four multiplies and three additions per output element before SiLU. Channels do not mix, so AMX matrix tiles would be poorly filled; contiguous channel work is a better fit for CPU vector execution. The CPU reference path converts BF16 input to FP32, constructs per-sequence history, calls grouped `conv1d`, applies SiLU, converts output back to BF16, and updates state. It repeats this work for every sequence. The direct C++ path reads four causal taps across contiguous channels, handles the first three history positions separately, applies SiLU, and writes state. It accepts both packed and padded token strides. Weights are packed once as `[W,C]` for channel-contiguous access. On the Xeon 6982P-C, a W4/C12288 weight tensor is 192 KiB and fits the 2 MiB private L2, while four BF16 token rows span 96 KiB, larger than the 48 KiB L1d. The design keeps weight reuse within a worker's channel walk and avoids the reference path's history tensor and grouped-convolution setup.

For `T` tokens, `C` channels, `B` sequences and window `W=4`, arithmetic is approximately `T*C*(4 multiplies + 3 additions + SiLU)`, plus `O(B*C*(W-1))` state traffic. A useful latency model is `t_conv ≈ N_calls*dispatch_cost + a*T*C + b*B*C*(W-1) + materialization_cost`.
The redesign targets dispatch, conversion and temporary materialization in the reference path. It still uses an FP32 intermediate for SiLU and BF16 conversion, so further fusion is possible. The model does not assume that all bytes reach DRAM; cache and allocator effects must be checked against measured times.

If the baseline convolution fraction of a complete layer is `f`, and only convolution changes by factor `s`, the first-order layer estimate is `1/(1-f+f/s)`. The trained-layer and serving measurements test this estimate; residual differences include cache behavior and other operators.

## Shape-dependent runtime choices

| Path | Choice | Evidence |
|---|---|---|
| Prefill, padded token stride and T ≤ 2048 | one-token task grain | Repeated padded A3B B1 operator sweeps found about 0.9–1.0 ms at grain 1 for T=1286; coarser grains were slower in this isolated case. |
| Other prefill | approximately T/64 token grain | Splits the actual token count across up to 64 workers and accommodates K3's separate Q/K/V calls and A3B's long/chunked prefill. |
| Decode B1–B3 | serial channel work | Avoids thread synchronization for small batches; B1 sweep was about 0.07 ms serial versus about 0.16–0.19 ms parallel. |
| Decode B4 | 64-channel grain | Two B4 sweeps favored this range over serial execution. |
| Decode B5+ | 256-channel grain | A measured middle grain; the padded B8 sweeps varied enough that no single grain consistently won. |

The implementation has a generic W ≥ 2 path, while the measured fast path is W=4. A model with another window needs its own parameter sweep and trained-checkpoint validation.

## Validation and operator evidence

The Docker semantic suite passed 84 configurations spanning windows 2–5, packed and padded prefill/decode input, ragged sequences, initial history, BF16/FP32 states, and continued decode. State tensors matched exactly; the largest prefill absolute output difference was 0.00024414 and the largest normalized RMS difference was 0.0001314.

The isolated operator pilot used 12,288 channels and trained-model-like shapes. It is a synthetic kernel measurement, separate from trained-layer and serving gains.

| Shape | Reference ms | Direct ms | Speedup |
|---|---:|---:|---:|
| A3B B4 prefill, padded token stride, 4096 tokens | 211.36 | 43.03 | 4.91× |
| B4 decode, padded row stride, per call | 1.913 | 0.619 | 3.09× |
| B8 decode, padded row stride, per call | 2.069 | 0.811 | 2.55× |

The corresponding raw evidence is in `operator_benchmark_v3.log`; the packed and padded grain sweeps are in `sweep_v2.log` through `sweep_v5.log`. All build, tests, trained-layer experiments, and serving runs execute in the `amx-a3b-bench` Docker container on the AMX server.

## Trained-model and serving evidence

K3 v3 trained layer0 used three independent Docker processes, paired A/B controls, and the same final AMX recurrence core in both arms. The convolution paired geometric means are 3.60× for the 256-token prefill, 6.09× for a ragged prefill, and 5.02× for the four-sequence replayed decode. The 1024-token prefill has a 10.09× paired geometric mean and a wide 7.20–18.72× process range; the median process is 7.62×. The complete-layer paired geometric means are 1.074× across the three prefill cases and 1.532× for the replayed decode. The recurrence core is unchanged, so its measured 1.029× prefill and 1.212× replayed-decode ratios are null controls and cannot be claimed as core optimization gains. No K3 end-to-end inference was run. The one-token replayed decode uses the layer harness's prefill-style convolution call; the A3B serving campaign is the evidence for the SGLang decode operator. All trained-layer outputs and recurrent states passed the existing oracle. See `K3_SUMMARY_v3.md` and `k3_summary_v3.json` for timings, Amdahl estimates and process ranges.

## Final A3B serving factorial

The five arms are two identical references, optimized KDA core only, direct convolution only, and both. The frozen six workloads use 128 generated tokens per request. Three independent model loads produced all 90 planned main cohorts and six separately instrumented B4 diagnoses inside the `amx-a3b-bench` Docker container. Both references have identical actual forward geometry and output IDs in all 18 case/load cells. Every direct arm dispatches the direct convolution in each of the 20 KDA layers on every forward; a silent fallback fails analysis.

The seven primary metrics follow the frozen `KDA_METRIC_CONTRACT.md` boundaries. Each value below is the geometric mean of within-load paired reference A/B mean divided by candidate time. Kernel and layer clocks are cumulative within the actual phase of the offered cohort; E2E is the median request. All seven metrics in this table use only cells whose reference A/B and candidate forward geometry match.

| Metric | Core only (18/18) | Conv only (17/18) | Both (18/18) |
|---|---:|---:|---:|
| prefill-kernel | 2.138× | 1.035× | 2.051× |
| prefill-KDA-layer | 1.069× | 1.456× | 1.548× |
| e2e-prefill | 1.047× | 1.364× | 1.536× |
| decode-kernel | 1.133× | 1.131× | 1.296× |
| decode-KDA-layer | 1.021× | 1.144× | 1.160× |
| e2e-decode | 1.041× | 1.130× | 1.101× |
| e2e-total | 1.032× | 1.206× | 1.240× |

The convolution-only column is a 17/18 matched subset, not a complete-matrix estimate. Its recurrence implementation is unchanged, so 1.035× prefill-kernel and 1.131× decode-kernel are null-control observations that can reflect cache effects and run variability. The joint arm is directly measured; its ratios are not products of the isolated gains.

The as-served E2E ratios include all 18 cells and actual scheduling:

| Metric | Core only | Conv only | Both |
|---|---:|---:|---:|
| e2e-prefill | 1.047× | 1.350× | 1.536× |
| e2e-decode | 1.041× | 1.134× | 1.101× |
| e2e-total | 1.032× | 1.204× | 1.240× |

The sole unmatched cell is the first load's B8 convolution-only cohort: its decode schedule changes from 128 forwards in the references to 254 forwards, with one sequence split from the other seven. That cell remains in as-served E2E. Convolution-only output IDs match the baseline in 57/57 requests; the core-only and joint arms each match in 24/57. Thus the convolution change preserves this campaign's generated content, while changing the recurrence can alter it.

The separate B4 stage diagnosis assigns 51.2–51.6% of baseline layer-1 prefill to short convolution. Its convolution timing ratio is 4.414–5.436× across the three loads, and the first-order Amdahl layer estimate is 1.662–1.717×. The uninstrumented, paired B4 prefill-layer ratios are 1.626–1.871×; these are measured separately from the instrumented stage clocks. Decode convolution timing is 1.796–1.841× in that diagnosis. The trained Kimi-K3 layer result above remains a layer replay, not full K3 serving.

The complete per-case baseline and candidate milliseconds, paired process ranges, A/A controls, output hashes and geometry audit are in `reports/kda_system/short_conv_20261127/a3b_factorial_v1/{SUMMARY.md,seven_metrics.json}` on the server. The source manifest fixes the model revision `e1df551a447157d4658b573f9a695d57658590e9`, serving plugin, SGLang source and direct-convolution binary. The final analysis JSON records its own source hash because the geometry audit was expanded after the campaign was frozen. K3 uses revision `f831ab66814297da540d832a5235f8e904f29d06`.

The updated working manuscript is generated in Docker at `paper/main.pdf` on the server, with tables rendered from the audited JSON and a rendering receipt in the campaign directory. A copy for Mac preview is `/Users/zhouyukun/Desktop/aone-workspace/amx-research/kda_amx_icml_20261127.pdf`.

