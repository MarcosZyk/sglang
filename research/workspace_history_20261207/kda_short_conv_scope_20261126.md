# Short convolution scope for Kimi KDA on AMX CPU

> Completion note (2026-11-27): The final implementation and layout-aware validation are recorded in [ENGINEERING.md](short_conv_support_20261127/ENGINEERING.md). Short convolution is treated as CPU baseline engineering and is excluded from the current paper contribution report. The plan below is retained as the earlier scope record.

## Verified architecture claim

Canonical softmax self-attention and DeepSeek MLA do not require a short convolution. In the audited SGLang 0.5.22 source, `LlamaAttention` runs QKV projection, RoPE, attention and output projection without a convolution (`sglang/srt/models/llama.py:153-278`). `DeepseekV2AttentionMLA` builds latent Q/KV projections; its CPU forward path runs fused QKV/RoPE, MLA attention and output projection without a convolution (`sglang/srt/models/deepseek_v2.py:1978`; `deepseek_common/attention_forward_methods/forward_mla_fused_rope_cpu.py:19-161`).

The comparison is especially direct inside Kimi-Linear-48B-A3B-Instruct. `KimiDecoderLayer` chooses `KimiDeltaAttention` for KDA layers and `DeepseekV2AttentionMLA` for its other attention layers (`sglang/srt/models/kimi_linear.py:542-577`). The checkpoint config sets `short_conv_kernel_size=4` and lists its KDA and full-attention layers. `KimiDeltaAttention` owns trained `qkv_conv1d` weights (`kimi_linear.py:254,395-441`). The SGLang KDA backend applies a packed QKV causal depthwise convolution with SiLU before splitting Q/K/V and entering the recurrence (`sglang/srt/layers/attention/linear/kda_backend.py:1000-1021,1081-1098`). This convolution is required to preserve this checkpoint's forward semantics.

The requirement is specific to this trained Kimi KDA attention block, not a mathematical requirement of every KDA recurrence or an operation unique to KDA among all linear attention designs. SGLang's Gated DeltaNet backend also applies a causal short convolution to packed QKV (`sglang/srt/layers/attention/linear/gdn_backend.py:1300-1332`). Scope all performance and novelty claims accordingly.

## Why this is now an optimization target

A separate one-model-load diagnostic of A3B decoder layer1 prefill attributed 244.84/480.42 ms (51.0%) to the short convolution for equal B4, and 50.2% for equal B8. The recurrence core occupied 3.8%-3.9% in these diagnostic cases. The uninstrumented three-load serving campaign measured 2.0693x for prefill recurrence core and 1.0056x for complete prefill layer1, with substantial non-core variation. The 51% figure is a profile composition, not a demonstrated convolution optimization gain.

The current correctness bridge specializes only `len(cache_indices)==1`; B>1 falls back to a per-sequence FP32 PyTorch grouped convolution with conversion, temporary window construction, SiLU and state writeback. That path is outside the current recurrence redesign. A four-tap depthwise operation offers little AMX tile reuse; the first optimization hypothesis is a batch-aware CPU vector path and fusion of conversions, activation and state updates. The choice of SIMD versus AMX and any gain must be tested, not assumed.

## Work plan and evidence gate

1. Freeze the exact W=4 causal convolution semantics: trained FP32 weights, BF16 activations, SiLU, initial-history and state-update behavior, chunked prefill, B1/B4/B8 and ragged batches.
2. Build a batch-aware baseline and a direct four-tap candidate inside Docker. Measure dispatch/setup, conversion, convolution arithmetic, state traffic and temporary bytes. Validate a cost model of per-sequence overhead plus token-by-channel work and memory traffic against actual geometries.
3. Run a paired factorial ablation on the same requests and model loads: current conv/current core, optimized conv/current core, current conv/optimized core, optimized conv/optimized core. Check tensor accuracy, state continuity, output IDs, actual batch geometry and A/A drift.
4. Keep the seven primary metrics in the fixed order; add prefill-conv and complete KDA attention timings as explanatory secondary metrics. Attribute complete-layer and E2E changes only when paired evidence supports them.

## Evidence snapshot

- Docker image: `sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`.
- Model revision: `e1df551a447157d4658b573f9a695d57658590e9`.
- Source SHA256: `kimi_linear.py=f5e2532aaf3a4ff504fa896e9801f84f5be2deb755821e97bf3b33cdd522b029`; `kda_backend.py=10ebda9c1c71a7d5ce0b5bb3044ab7ff01f35b3afd3012ed6a4f4191334ab278`; `deepseek_v2.py=1edf877e54ca6acf37e2d7dccb1704054175e2b78b8737bb9b617ffc97a2134e`; `llama.py=1fb809c1ba88cdda6d87ea14193cb35de727f376987e07ec8dc57d47bdee8aab`.
- Diagnostic raw data: `reports/kda_system/serving_layer_ablation_20261126/layer1_prefill_breakdown_20261126/profile_diag_v1/profile.jsonl`; locally mirrored as `kda_layer1_prefill_profile_20261126.jsonl`.
- Main seven-metric review: `reports/kda_system/serving_layer_ablation_20261126/seven_metric_review_20261126/`; locally mirrored as `kda_seven_metric_review_20261126.json`.
