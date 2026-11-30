# GPU-flow V6 vs AMX KDA graph

The fixed GPU-flow baseline is commit `5938e4cc27` on `research/amx-kda-cpu-20261130`. This directory adds a separate A/B operator and first comparison evidence. Read [the Chinese report](COMPARISON_8K_FIRST_PASS_CN.md) before using its performance numbers: kernel and layer A/A gates did not pass.

Inside the AMX server's `amx-a3b-bench` Docker container:

```sh
python3 /workspace/research/kda_system/gpu_graph_ab_v1_20261130/build_ab.py
python3 /workspace/research/kda_system/gpu_graph_ab_v1_20261130/validate_ab.py
python3 /workspace/research/kda_system/gpu_graph_ab_v1_20261130/paired_8k_steady.py
```

The serving runner uses the shared pipeline lock, records source and binary hashes, and writes a new report directory under `/workspace/reports/kda_system/gpu_graph_ab_v1_20261130`. Run `analyze_pair.py <report-directory>` after copying the report to the Mac. The 8K request is two 4K EXTEND forwards and one output token.

The [2x4K core phase breakdown](CORE_PHASE_BREAKDOWN_2X4K_CN.md) expands both arms into their internal stages. It uses instrumented binaries for attribution only; the report explains the critical-worker clock and the head/CPU rotation checks. Reproduce with `core_phase_profile_2x4k.py` and summarize with `analyze_core_phase.py`.

The core ablation used `ablate_core_2x4k_pool_aa.py --rep {0,1,2} --out <new-report-directory>` in three fresh Docker processes. The output pool is reserved before timing, and every timed window asserts zero pool misses. `analyze_core_ablation_2x4k_pool_aa.py` summarizes its A/A controls and design toggles. The earlier `ablate_core_8k.py` and `ablate_core_2x4k.py` lacked that pool and are retained only to document the page-fault confounder.

`cleanup_stale_shm.py` removes only owned, unreferenced DeepSpeed IPC files when the pipeline lock is free and no serving process is active. It records a receipt. The standby `amx-explore` container was restored after this campaign.
