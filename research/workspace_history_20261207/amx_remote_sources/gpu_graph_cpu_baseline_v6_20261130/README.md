# GPU-flow CPU baseline V6

This directory contains the GPU-aligned KDA CPU baseline and its A3B 8K serving profile. See [the Chinese report](BASELINE_8K_BREAKDOWN_CN.md) for the exact execution path, validation, seven-metric status, and latency breakdown.

Build and validate inside the AMX server's `amx-a3b-bench` Docker container:

```sh
python3 /workspace/research/kda_system/gpu_graph_cpu_baseline_v6_20261130/build_v6.py
python3 /workspace/research/kda_system/gpu_graph_cpu_baseline_v6_20261130/validate_v6.py
python3 /workspace/research/kda_system/gpu_graph_cpu_baseline_v6_20261130/validate_core_v6.py
```

For ordinary serving, set `PYTHONPATH=/workspace/research/kda_system/gpu_graph_cpu_baseline_v6_20261130/serving_plugin` and `AMX_KDA_V6_SERVING=1` in the existing SGLang launch. This loads V6 plus the preallocated activation and MoE workspaces. The serving plugin passed a Docker import smoke check; the end-to-end 8K profile exercised the same component stack through the profiler plugin.

The serving profiler is `profile_a3b_8k.py`. It takes the shared pipeline lock and records two 4K EXTEND calls per 8K request.
