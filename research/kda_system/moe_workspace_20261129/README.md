# A3B BF16 routed MoE reusable workspace

This opt-in implementation keeps the installed SGLang 0.5.22 operator as the
reference. The isolated `sgl_moe_workspace.fused_experts_cpu` differs from its
CPU MoE source only in accepting caller-owned index and data scratch buffers.
The model reserves and touches both buffers once during construction, before
any measured forward. Sequential A3B routed MoE layers reuse them.

## Files

- `build_extension.py`: builds the isolated C++ operator inside the existing Docker image.
- `runtime.py`: model-owned workspace, capacity/concurrency checks, and A/B dispatch.
- `serving_plugin/sitecustomize.py`: opt-in normal serving activation.
- `plugin/`: selected-layer profile activation for `run_a3b.py`.
- `test_extension.py`: BF16 bitwise reference check and insufficient-capacity check.
- `run_a3b.py`, `analyze.py`: 3-model-load, 6-repetition A1/B/A2 experiment and paired analysis.
- `A3B_MOE_WORKSPACE_AB_20261129.md`: main paired results, scope, and evidence.
- `build_breakdown_extension.py`, `breakdown_plugin/`, `run_breakdown.py`,
  `analyze_breakdown.py`: separate selected-layer C++ phase diagnostic.
- `A3B_KDA_LAYER_MOE_BREAKDOWN_20261129.md`: layer and MoE kernel breakdown.
- `shadow_plugin/`, `run_shadow.py`: real A3B per-layer BF16 output comparison
  against the original op, with two poisoned scratch patterns.
- `probe_minor_faults.py`, `A3B_MOE_CORRECTNESS_AND_MEMORY_20261129.md`:
  memory-fault diagnostic and correctness evidence.
- `build_chunk_tune.py`, `chunk_tune_plugin/`, `run_chunk_tune.py`: runtime
  N-block chunk sweep on real A3B layer-1 MoE inputs. The default 3/16 L2
  chunk counts remain in serving because tested alternatives did not improve latency.
- `run_text_quality.py`: baseline/candidate A3B streaming text validation.
- `A3B_MOE_AUDIT_CHUNK_TEXT_20261129.md`: scratch audit, chunk results,
  and normal-text output evidence.

## Docker use

Build inside `amx-a3b-bench`:

```sh
sudo -n docker exec -w /workspace amx-a3b-bench python /workspace/research/kda_system/moe_workspace_20261129/build_extension.py
sudo -n docker exec -w /workspace amx-a3b-bench python /workspace/research/kda_system/moe_workspace_20261129/test_extension.py
```

For a normal A3B server launch, use the original SGLang command with these
environment variables inside Docker:

```text
PYTHONPATH=/workspace/research/kda_system/moe_workspace_20261129/serving_plugin
AMX_MOE_WORKSPACE_SERVING=1
AMX_MOE_DEFAULT_VARIANT=candidate
AMX_MOE_WORKSPACE_MAX_TOKENS=4096
```

The serving plugin installs the existing GPU-flow KDA CPU baseline, then the
workspace variant. It was import-checked. The full serving A/B numbers were
collected with the separate profiler plugin; the candidate operator and runtime
are the same. The variant requires BF16 unquantized packed weights, one model
forward at a time, at most 4,096 prefill tokens and no more threads than at
model construction. It checks actual buffer capacity at every candidate call.
The decoded path falls back to the installed MoE operator.

The A/B runner reads the frozen `M_B1` request from
`reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4`,
takes its first 1,024 input tokens, and generates one token. Run it in Docker
when port 30000 is free. It uses the existing SGLang command, 64 physical cores,
and an exclusive pipeline lock. The optional `AMX_MOE_AB_LOADS`,
`AMX_MOE_AB_REPS` and `AMX_MOE_AB_TOKENS` environment variables configure
validation runs. The default is 3 loads and 4 repetitions; the recorded result
set `AMX_MOE_AB_REPS=6`.
