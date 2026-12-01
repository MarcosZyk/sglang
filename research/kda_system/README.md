# AMX CPU KDA research snapshot

## Current contribution scope (2026-12-01)

The research focus is two AMX CPU graph designs:

1. **Head-owned simplified recurrence.** Assign one request/head state chain to one CPU core. Keep its state and chunk scratch local, use a direct triangular solve, and avoid the GPU-flow port's full block inverse, U/Z recomputation, state snapshots, and separate readout. The KDA recurrence is unchanged; the execution graph and scheduling are redesigned for CPU locality.
2. **Cooperative execution within a head.** Prepare Q/K-dependent chunk data once, share it within a small core team, then split the value rows and private state across cores. Local window synchronization lets A3B's 32 heads use up to 64 physical cores without duplicating preparation.

These are the two design contributions to develop and ablate. Correct GPU-to-CPU porting, FP32 short convolution, MoE scratch reuse, and activation allocation remain baseline engineering.

[Gate-stage fusion](cooperative_head_20261130/fused_gate_20261201/REPORT_CN.md) was evaluated and **dropped from the active design and paper contribution scope**. Its raw-gate-to-core microbenchmark improved, but the A3B layer and TTFT did not show a stable benefit, and its real 4K numerical check missed the proposal's strict threshold. The isolated code and measurements remain as a negative ablation; no default serving path selects it.

The latest [A3B head-graph ablation](head_graph_ablation_20261201/REPORT_CN.md) compares the GPU-flow CPU baseline, the head-owned AMX graph, and the cooperative two-core graph on 4K/8K serving, with seven metrics and a selected-layer breakdown. The earlier [V2 comparison](gpu_graph_ab_v2_20261201/README.md) measures GPU-flow baseline V7 against the AMX core with AVX-512 Q/K reduction, both called through one C++ KDA operator per layer. Its [integration report](gpu_graph_ab_v2_20261201/INTEGRATION_8K_CN.md) records validation and 8K serving results. The [4K motivation study](motivation_20261201/MOTIVATION_4K_CN.md) analyzes why the 64-worker GPU-flow port is slower than the 32-head-owner AMX core. The [unchunked 8K–64K serving study](motivation_20261201/UNCHUNKED_LONG_CN.md) checks whether that result changes for a single long prefill forward. The V6 path below is the historical 2026-11-30 snapshot. This remains a research overlay for the installed SGLang CPU package, not a change to the upstream wheel.

This directory records the CPU KDA implementation exercised in the A3B serving work through 2026-11-30. It is an **opt-in research overlay** for the installed SGLang CPU 0.5.22 package. The fork's `main` branch at `3178f3959fbf657bc0343529898d0b1f534890ad` is older than that installed package; copying this directory into a checkout alone does not integrate these operators into that checkout's wheel.

[CHANGELOG.md](CHANGELOG.md) records which source is active, why each change was made, and where validation lives. [SOURCE_SHA256.txt](SOURCE_SHA256.txt) records the original snapshot bytes; V6 has its own build receipt and serving status hashes. [METRIC_CONTRACT.md](METRIC_CONTRACT.md) fixes the seven reporting boundaries.

## Historical V6 A3B serving path

```text
SGLang CPU 0.5.22 model forward
  input projection
  -> kda_gpu_graph_baseline_v6::forward (one Python-to-C++ operator call)
       short convolution + SiLU/BF16
       gate/beta preparation
       kda_gpu_port_v6::core_prefill_prefix (GPU-dataflow C64 CPU port)
       gated RMSNorm
  -> output projection
  -> original SGLang routed MoE GEMMs with reusable caller-owned scratch
  -> next layer
```

`gpu_graph_cpu_baseline_v6_20261130/serving_plugin` installs the V6 KDA and existing MoE adapters, then activates the bounded startup-reserved CPU tensor pool only during A3B model forward. Its component stack was exercised by the 8K selected-layer profile; the plain serving plugin passed an import smoke check. The pool and MoE workspace are baseline engineering repairs; they are not KDA core redesign gains.

| Component | V6 snapshot source | Role |
| --- | --- | --- |
| GPU-flow recurrent core | [gpu_graph_cpu_baseline_v6_20261130/kda_gpu_port_v6.cpp](gpu_graph_cpu_baseline_v6_20261130/kda_gpu_port_v6.cpp) | C64 GPU-flow port with repaired prefix and GPU branch matching |
| One-call KDA operator | [gpu_graph_cpu_baseline_v6_20261130/kda_gpu_graph_baseline_v6.cpp](gpu_graph_cpu_baseline_v6_20261130/kda_gpu_graph_baseline_v6.cpp) | Convolution, gate/beta/prefix, core, output norm |
| Short convolution | [short_conv_20261127/direct_short_conv.cpp](short_conv_20261127/direct_short_conv.cpp), [gate_prealloc_20261128/direct_short_conv_fused_v2.cpp](gate_prealloc_20261128/direct_short_conv_fused_v2.cpp) | Decode and fused prefill implementations |
| Routed MoE scratch | [moe_workspace_20261129/build_extension.py](moe_workspace_20261129/build_extension.py), [runtime.py](moe_workspace_20261129/runtime.py) | Patches the installed SGLang CPU MoE source to accept preallocated buffers; GEMM algorithm unchanged |
| A3B activation pool | [allocator_reuse_20261129/cpu_pool.cpp](allocator_reuse_20261129/cpu_pool.cpp), [plan.json](allocator_reuse_20261129/plan.json) | Reserves large tensor storage before model forward |
| AMX recurrent candidate | [cache_tuning_20261111/kda_cache.cpp](cache_tuning_20261111/kda_cache.cpp) | Separate experimental redesign; **not loaded by the active baseline** |
| Earlier unified candidate | [gate_prealloc_20261128/kda_unified_v5.cpp](gate_prealloc_20261128/kda_unified_v5.cpp) | Optional wrapper for the AMX candidate; **not the active baseline** |

The GPU-flow baseline is a port of SGLang v0.5.23 FLA/Triton source at `297e54fd105e974cdf401e5b4d20253a22c16f90`, not an upstream native CPU implementation or an instruction-level GPU emulator. Its port contract and source mapping are in [gpu_naive_port_v5_20261111](gpu_naive_port_v5_20261111/BASELINE_CONTRACT.md). The V6 operator scope, remaining CPU adaptations and 8K measurements are in [gpu_graph_cpu_baseline_v6_20261130/BASELINE_8K_BREAKDOWN_CN.md](gpu_graph_cpu_baseline_v6_20261130/BASELINE_8K_BREAKDOWN_CN.md).

## Historical V6 build and activate

Run builds and experiments **inside Docker** with this checkout mounted at `/workspace`. These scripts use the installed SGLang CPU 0.5.22 and PyTorch 2.14.0+cpu from the validated image `sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`. The MoE builder reads the installed `sglang/kernels/aot/csrc/cpu/moe.cpp`; it checks its expected source text before replacing allocations.

```sh
python /workspace/research/kda_system/short_conv_20261127/build.py
python /workspace/research/kda_system/gate_prealloc_20261128/build_conv_fused_v2.py
python /workspace/research/kda_system/gpu_naive_port_v5_20261111/build.py
python /workspace/research/kda_system/gpu_graph_cpu_baseline_v6_20261130/build_v6.py
python /workspace/research/kda_system/moe_workspace_20261129/build_extension.py
python /workspace/research/kda_system/allocator_reuse_20261129/build_pool.py
```

Add these variables to the existing A3B SGLang launch inside that container:

```sh
PYTHONPATH=/workspace/research/kda_system/gpu_graph_cpu_baseline_v6_20261130/serving_plugin
AMX_KDA_V6_SERVING=1
AMX_MOE_DEFAULT_VARIANT=candidate
AMX_MOE_WORKSPACE_MAX_TOKENS=4096
```

The pool plan is tied to **Kimi-Linear-48B-A3B-Instruct, BF16, batch 1, and at most 4096 tokens per prefill forward**. A longer request can pass by using multiple prefill forwards. The MoE workspace assumes sequential model forwards; the KDA serving adapter only supports its documented EXTEND and one-token DECODE modes. Recompute the allocation plan and revalidate when model geometry, kernels, concurrency, or token limits change.

For V6 checks, run `gpu_graph_cpu_baseline_v6_20261130/validate_v6.py` and `validate_core_v6.py` after the build; these checks use the frozen V5 as an independent staged reference and FP64 recurrence as a mathematical oracle. The A3B 8K selected-layer serving profile and its raw trace are in [gpu_graph_cpu_baseline_v6_20261130](gpu_graph_cpu_baseline_v6_20261130/BASELINE_8K_BREAKDOWN_CN.md).

## Evidence and provenance

The V6 8K trace, validation JSON and binary/source hashes are included with its report. Model files, compiled extensions, cache contents and paper artifacts remain in the AMX project. Do not treat the included diagnostic timings as a new paired KDA speedup measurement. In particular, allocator and MoE workspace gains must not be attributed to recurrent-core redesign.
