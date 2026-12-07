# AMX CPU KDA research snapshot

> **最新实验与修复需求（2026-12-07）**：论文 §3/§5 全量实验数据项与 Conduction 修复规范见 [PAPER_EXPERIMENT_REQUIREMENTS_AND_FIXES_CN.md](PAPER_EXPERIMENT_REQUIREMENTS_AND_FIXES_CN.md)。

## Current contribution scope (2026-12-02)

The [decode repair and custom study](decode_custom_20261202/README_CN.md) now separates a clean AVX-512 three-stage GPU-shaped CPU baseline from whole-head fusion and row/algebra microkernel ablations. Three A3B model loads, 108 main cohorts and 783 requests give paired complete-decode-operator ratios of 1.438×/1.386×/1.364×/1.326× for B1/4/8/16; all operator contrasts fail the maximum A/A≤5% gate and remain diagnostic. E2E total changes by roughly 0–1%, with no stable gain established. The 687 primary numerical checks pass and all serving token IDs match; the strict historical 32-step state comparison passes 58/60 cases, with two safe-gate convolution-rounding exceptions preserved and isolated. This remains an opt-in overlay. [Report](decode_custom_20261202/evidence/REPORT_CN.md) and [publication notes](decode_custom_20261202/PUBLICATION_CN.md) give the boundaries and frozen dependencies.

The AMX CPU prefill study follows three stages:

1. **Head-owned simplified recurrence.** Use direct triangular substitution and immediate readout/state updates within each head, avoiding the GPU-flow port's full inverse, extra operand transforms and per-chunk state snapshots. Heads execute in parallel. The original GPU state kernel also advances chunks sequentially.
2. **Bounded preparation/consume windows.** Prepare W chunks before consuming them consecutively to improve state/scratch locality under the CPU cache hierarchy. Logical per-chunk state accesses remain; the current private-window implementation has no asynchronous phase overlap.
3. **Value parallelism within a head.** At fixed C/W, split value rows and disjoint state slices across two workers. The private mode repeats preparation on both workers; shared preparation is a separate synchronization/ownership choice.

The [three-step ablation](three_step_ablation_20261202/evidence/REPORT_CN.md) directly measures G → C32/pv1/W1 → C32/pv1/W8 → C32/pv2/W8 through one serving stack with fixed AMX decode. Three fresh A3B model loads and 108 main requests give paired prefill-core ratios of 2.327×, 1.086× and 1.164×; a separate direct G→final contrast gives 3.027× core, 1.129× e2e-prefill and 1.064× e2e-total. G is a GPU-dataflow CPU port; the first step includes implementation/microkernel and C64→C32 changes. All core contrasts fail the maximum A/A≤5% gate and remain diagnostic. Value parallelism alone has no stable total-request gain in this workload.

Supporting evidence includes the [temporary-buffer reuse fix](intra_head_allocation_fix_20261202/evidence/REPORT_CN.md), [C/W state-I/O study](state_io_cw_study_20261202/evidence/REPORT_CN.md), [pipeline origin audit](pipeline_origin_audit_20261202/README_CN.md), and [theory](three_step_ablation_20261202/THEORY_CN.md). [Publication notes](three_step_ablation_20261202/PUBLICATION_CN.md) describe archived build inputs and Docker prerequisites.

Correct GPU-to-CPU porting, FP32 short convolution, MoE scratch reuse, and activation allocation remain baseline engineering.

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
