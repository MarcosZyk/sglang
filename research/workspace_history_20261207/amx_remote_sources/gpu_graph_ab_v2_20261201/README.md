# A3B GPU-flow baseline V7 vs AVX-normalized AMX graph

Read the [integration and 8K serving report](INTEGRATION_8K_CN.md) for measured results and A/A limits. The [4K CPU occupancy check](../core_occupancy_20261201/CORE_OCCUPANCY_4K_CN.md) measures actual worker CPU time for the two recurrent cores.

This directory is the versioned serving integration after the Q/K normalization review. The public C++ operator still runs the same four KDA stages after input projection: short convolution, gate/beta, recurrent core, and gated RMSNorm. Python calls it once per KDA layer.

- Baseline arm: `kda_gpu_port_v7` (C64 GPU-flow graph). V7 keeps the V6 reduction and graph; its FP32 scale and BF16 output conversion use AVX-512. It is bitwise equivalent to V6 on the checked inference inputs. See [the baseline check](../gpu_graph_cpu_baseline_v7_20261201/V7_BASELINE_CHECK_CN.md).
- AMX arm: `kda_cache_vecnorm` (C32, mode 7, tune 447). Its only change from the frozen AMX candidate is AVX-512 Q/K sum reduction. See [the isolated check](../avx_norm_v1_20261201/VECNORM_CHECK_CN.md).

Build in `amx-a3b-bench` Docker, in order:

```sh
python3 /workspace/research/kda_system/gpu_graph_cpu_baseline_v7_20261201/build_v7.py
python3 /workspace/research/kda_system/avx_norm_v1_20261201/build_vecnorm.py
python3 /workspace/research/kda_system/gpu_graph_ab_v2_20261201/build_ab_v2.py
python3 /workspace/research/kda_system/gpu_graph_ab_v2_20261201/validate_ab_v2.py
python3 /workspace/research/kda_system/gpu_graph_ab_v2_20261201/check_chunk_equivalence.py
```

The [8K serving runner](paired_8k_steady_v2.py) uses A/B/A windows, a shared pipeline lock, the established MoE workspace and activation pool, and checks that the selected layer calls the C++ operator once per model forward. [The 32-token smoke runner](smoke_8k_32tok_v2.py) checks continuous generation. Both write full evidence under `/workspace/reports/kda_system/gpu_graph_ab_v2_20261201`; copy reports to this directory's `evidence/` and run `analyze_pair.py <copied report directory>`. The standby `amx-explore` container should be paused only during measurement and resumed afterward.
