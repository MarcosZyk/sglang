# K3 layer0 on the SGLang CPU serving path

This probe executes one trained Kimi-K3 KDA layer through SGLang's HTTP request, scheduler, model forward, `KimiK3DecoderLayer` boundaries, and native K3 projection and MLP modules. The config is truncated to one layer. The layer0 weights are real K3 BF16/FP32 checkpoint values; the embedding, final normalization, and LM head remain dummy weights. Generated token IDs therefore are only a forward smoke check, not K3 model quality or end-to-end performance.

## Relationship to A3B serving

| Part | A3B serving layer1 | K3 serving layer0 |
| --- | --- | --- |
| Model class | `KimiLinearForCausalLM` in `kimi_linear.py` | `KimiK3LinearForCausalLM` in `kimi_k3.py` |
| KDA input | Low-rank gate layout | Fused full-rank `[q,k,v,g]` plus `b/f_a/f_b` |
| KDA operator | `kda_gpu_graph_baseline::forward` once | The same C++ operator once |
| Wide projection kernel | SGLang packed BF16 AMX linear | SGLang packed BF16 AMX linear |
| Residual | Ordinary layer residual | K3 attention residual bank, block size 12 |
| FFN in selected layer | Routed MoE, `fused_experts_cpu` AMX | Dense `KimiK3MLP`, packed AMX gate/up and down, SiTU |
| Dense A3B comparison | A3B layer0 uses `LlamaMLP` with SiLU | K3 layer0 uses `KimiK3MLP` with SiTU |

The two models share the SGLang serving infrastructure and CPU linear method, but their model graphs are different. Merely changing the weights and chosen layer in the A3B model would skip K3's full-rank gate, attention residual bank, and SiTU.

## CPU integration

`k3_runtime.py` keeps SGLang's K3 layer order and boundaries. It replaces the GPU-only KDA body with the same C++ operator used by the A3B CPU baseline. It also provides CPU compatibility for the CUDA stream constructed during K3 model initialization, the unused full-attention backend of a KDA-only truncated model, and the K3 residual-bank mix, which SGLang 0.5.22 otherwise sends to Triton. The bank uses SGLang's own eager `aggregate_stream_torch` reference. K3's small `b/f_a/f_b` path follows native `kimi_k3_tiny_gemm`, which falls back to `F.linear` on this CPU; it is not counted among the packed AMX calls.

The checkpoint loader reads 23 layer0 tensors and maps them through SGLang's native weight loader into 17 fused parameters. The selected model revision is `f831ab66814297da540d832a5235f8e904f29d06`.

## Checks

- Real-weight 8-token and 1024-token HTTP requests completed. The clean probe also traversed seven decode calls during SGLang startup warmup; those calls used the same KDA C++ operator adapter.
- The 1024-token CPU profiler recorded five `sgl_kernel::weight_packed_linear` calls, three `sgl_kernel::rmsnorm_cpu` calls, and one `kda_gpu_graph_baseline::forward` in the K3 layer. The qkvg, output, gate/up, and down projections all report AMX dispatch.
- A separate CPU computation on the captured 1024-token layer input matched the native layer return with normalized RMS error **0.00772**. Its largest checked intermediate error was **0.01019** at the KDA operator output; all checked intermediates were below 0.02.
- K3 layer0 returns the MLP contribution while SGLang carries the attention residual in its residual stream. The older hand-built `profile_k3_prefill_layer.py` calculates the completed attention-plus-MLP sum and is an arithmetic diagnostic, not the native SGLang layer boundary or serving profile.

Evidence: [8-token dispatch](evidence/real_8/status.json), [1024-token dispatch](evidence/real_1024_dispatch/status.json), [1024-token numerical validation](evidence/real_1024_validation/layer_validation.json), and [clean real-weight serving probe](evidence/real_1024_clean/status.json).

The profiler and tensor-capture runs add substantial overhead. Their latency fields are diagnostics, not seven-metric performance measurements.

## Reproduce

Run project programs inside the Docker container:

```sh
sudo docker exec amx-a3b-bench python /workspace/research/kda_system/k3_sglang_layer_20261128/prepare_model.py
sudo docker exec amx-a3b-bench python /workspace/research/kda_system/k3_sglang_layer_20261128/run_real_layer_probe.py
```

Set `AMX_K3_PROFILE_OPS=1` for a one-request custom-op trace, or `AMX_K3_CAPTURE_LAYER=1` for the tensor comparison. The validation script consumes the resulting report directory.

Environment: SGLang 0.5.22; container image `sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`; installed `kimi_k3.py` SHA256 `06fc992598e7a35918590360b65fb81d0566addc3b58278ac1819aad9055da4b`.
