# Unified KDA v3: preallocated prefill norm

Build inside the existing Docker container:

```sh
/opt/.venv/bin/python /workspace/research/kda_system/gated_norm_prealloc_20261128/build_v3.py
```

For normal SGLang serving, set:

```sh
PYTHONPATH=/workspace/research/kda_system/gated_norm_prealloc_20261128
AMX_KDA_UNIFIED_PLUGIN=1
AMX_UNIFIED_CORE=optimized
AMX_UNIFIED_SHADOW=0
```

The loader installs `unified_runtime_v3.py`. At the start of each CPU prefill model call, it computes the local KDA head count from the loaded model and asks the C++ operator to reserve the current `tokens × heads × 128` workspace. It pre-touches pages on growth and retains capacity for sequential KDA layers and later calls on the same thread. The operator requires this reserve before direct prefill calls. Decode retains the v2 norm path.

The workspace contains two full FP32 buffers plus one `[tokens, heads]` FP32 mean buffer; each KDA output is still a newly owned BF16 tensor. Capacity grows with the largest observed prefill per thread and stays allocated until that thread exits. The first growth belongs to the request's total time; it is outside the KDA-layer norm timer.

`validate_v3.py` checks the prefill output and state bitwise against the staged reference. `k3_layer_v3.py` checks real K3 layer0 output and state bitwise against v2, then validates the complete layer against its oracle. `a3b_prefill_layer_v3.py` runs the selected A3B SGLang layer with prefill-only instrumentation. The measured evidence is in the adjacent `REPORT_CN.md` on the Mac copy and in `/workspace/reports/kda_system/gated_norm_prealloc_20261128/REPORT_CN.md` on the server.
