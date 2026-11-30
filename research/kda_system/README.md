# AMX CPU KDA research snapshot

This directory records the CPU KDA implementation exercised in the A3B serving work through 2026-11-29. It is an **opt-in research overlay** for the installed SGLang CPU 0.5.22 package. The fork's `main` branch at `3178f3959fbf657bc0343529898d0b1f534890ad` is older than that installed package; copying this directory into a checkout alone does not integrate these operators into that checkout's wheel.

[CHANGELOG.md](CHANGELOG.md) records which source is active, why each change was made, and where validation lives. [SOURCE_SHA256.txt](SOURCE_SHA256.txt) records the published source and plan bytes. [METRIC_CONTRACT.md](METRIC_CONTRACT.md) fixes the seven reporting boundaries.

## Active A3B serving path

```text
SGLang CPU 0.5.22 model forward
  input projection
  -> kda_gpu_graph_baseline::forward (one Python-to-C++ operator call)
       short convolution + SiLU/BF16
       gate/beta preparation
       kda_gpu_port_v5::core (GPU-dataflow C64 CPU port)
       gated RMSNorm
  -> output projection
  -> original SGLang routed MoE GEMMs with reusable caller-owned scratch
  -> next layer
```

`allocator_reuse_20261129/pool_plugin` installs the above KDA and MoE adapters, then activates a bounded, startup-reserved CPU tensor pool only during A3B model forward. It is the latest validated serving combination. The pool and MoE workspace are baseline engineering repairs; they are not KDA core redesign gains.

| Component | Active source | Role |
| --- | --- | --- |
| GPU-flow recurrent core | [gpu_naive_port_v5_20261111/kda_gpu_port_v5.cpp](gpu_naive_port_v5_20261111/kda_gpu_port_v5.cpp) | Frozen C64 reference dataflow |
| One-call KDA operator | [gpu_graph_cpu_baseline_20261128/kda_gpu_graph_baseline.cpp](gpu_graph_cpu_baseline_20261128/kda_gpu_graph_baseline.cpp) | Convolution, gate/beta, core, output norm |
| Short convolution | [short_conv_20261127/direct_short_conv.cpp](short_conv_20261127/direct_short_conv.cpp), [gate_prealloc_20261128/direct_short_conv_fused_v2.cpp](gate_prealloc_20261128/direct_short_conv_fused_v2.cpp) | Decode and fused prefill implementations |
| Routed MoE scratch | [moe_workspace_20261129/build_extension.py](moe_workspace_20261129/build_extension.py), [runtime.py](moe_workspace_20261129/runtime.py) | Patches the installed SGLang CPU MoE source to accept preallocated buffers; GEMM algorithm unchanged |
| A3B activation pool | [allocator_reuse_20261129/cpu_pool.cpp](allocator_reuse_20261129/cpu_pool.cpp), [plan.json](allocator_reuse_20261129/plan.json) | Reserves large tensor storage before model forward |
| AMX recurrent candidate | [cache_tuning_20261111/kda_cache.cpp](cache_tuning_20261111/kda_cache.cpp) | Separate experimental redesign; **not loaded by the active baseline** |
| Earlier unified candidate | [gate_prealloc_20261128/kda_unified_v5.cpp](gate_prealloc_20261128/kda_unified_v5.cpp) | Optional wrapper for the AMX candidate; **not the active baseline** |

The GPU-flow baseline is a port of SGLang v0.5.23 FLA/Triton source at `297e54fd105e974cdf401e5b4d20253a22c16f90`, not an upstream native CPU implementation or an instruction-level GPU emulator. Its port contract and source mapping are in [gpu_naive_port_v5_20261111](gpu_naive_port_v5_20261111/BASELINE_CONTRACT.md). The one-call operator's exact scope and limitations are in [gpu_graph_cpu_baseline_20261128/README.md](gpu_graph_cpu_baseline_20261128/README.md).

## Build and activate

Run builds and experiments **inside Docker** with this checkout mounted at `/workspace`. These scripts use the installed SGLang CPU 0.5.22 and PyTorch 2.14.0+cpu from the validated image `sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`. The MoE builder reads the installed `sglang/kernels/aot/csrc/cpu/moe.cpp`; it checks its expected source text before replacing allocations.

```sh
python /workspace/research/kda_system/short_conv_20261127/build.py
python /workspace/research/kda_system/gate_prealloc_20261128/build_conv_fused_v2.py
python /workspace/research/kda_system/gpu_naive_port_v5_20261111/build.py
python /workspace/research/kda_system/gpu_graph_cpu_baseline_20261128/build_baseline.py
python /workspace/research/kda_system/moe_workspace_20261129/build_extension.py
python /workspace/research/kda_system/allocator_reuse_20261129/build_pool.py
```

Add these variables to the existing A3B SGLang launch inside that container:

```sh
PYTHONPATH=/workspace/research/kda_system/allocator_reuse_20261129/pool_plugin
AMX_POOL_SERVING=1
AMX_MOE_DEFAULT_VARIANT=candidate
AMX_MOE_WORKSPACE_MAX_TOKENS=4096
```

The pool plan is tied to **Kimi-Linear-48B-A3B-Instruct, BF16, batch 1, and at most 4096 tokens per prefill forward**. A longer request can pass by using multiple prefill forwards. The MoE workspace assumes sequential model forwards; the KDA serving adapter only supports its documented EXTEND and one-token DECODE modes. Recompute the allocation plan and revalidate when model geometry, kernels, concurrency, or token limits change.

For isolated checks, run `gpu_naive_port_v5_20261111/validate.py`, `gpu_graph_cpu_baseline_20261128/validate_baseline.py`, `moe_workspace_20261129/test_extension.py`, and `allocator_reuse_20261129/test_pool.py` in the same Docker environment. The A3B end-to-end check is `allocator_reuse_20261129/run_e2e_correctness.py`; it requires the model and serving setup described in that directory.

## Evidence and provenance

The included reports summarize the original validation. The original raw JSON traces, model files, compiled extensions, cache contents, and paper artifacts remain in the AMX project and are intentionally absent from this source branch. Do not treat the included diagnostic timings as a new paired KDA speedup measurement. In particular, allocator and MoE workspace gains must not be attributed to recurrent-core redesign.
