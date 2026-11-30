# SGLang GPU-dataflow KDA CPU port

This directory contains a CPU port of SGLang v0.5.23 FLA/Triton KDA. GPU source commit: 297e54fd105e974cdf401e5b4d20253a22c16f90. The port preserves GPU phase organization and uses stock CPU primitives. BASELINE_CONTRACT.md and SOURCE_MAPPING.md define its boundary with the AMX redesign.

## Entry points

- kda_gpu_port_v5.cpp: independent CPU numerical core, with no call to a project-optimized KDA kernel.
- build.py: standard -O3/native/AVX-512/OpenMP build; CPUBlas BF16 products already use AMX.
- preflight.py: independent recurrence, primitive and shared-adapter preflight.
- sglang_runtime_v2.py: recommended shared SGLang adapter, selecting gpu_naive, amx_C64 or amx_C32.
- validate_sglang_frontend.py: calls the original SGLang extend method and patched CPU decode method on both gate branches and trained H32 ragged input.
- prepare_bench.py/run_bench.sh/bench_worker.py/analyze_bench.py: frozen minimal comparison with baseline A/A controls.

The primary core API is torch.ops.kda_gpu_port_v5.core(q,k,v,g,beta,states,idx,cu,64,True,force_prefill). QKV are BF16 [T,H,128], gates FP32 [T,H,128], beta FP32 [T,H], persistent state FP32 [slot,H,V,K], and independent slot indices/boundaries int32. The core returns (fresh output, states alias). Gate activation is shared in the adapter. The diagnostic forward API separately returns eight phase times.

## Run inside Docker

Use the existing amx-a3b-bench container as user1458538:495 in /workspace. The host project root is /home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research. Clear LD_PRELOAD. Compilation and untimed validation can use taskset -c30 while no overlapping benchmark is running.

Build:

    docker exec -e LD_PRELOAD= -e MAX_JOBS=1 -u1458538:495 -w/workspace amx-a3b-bench taskset -c30 python research/kda_system/gpu_naive_port_v5_20261111/build.py

Preflight and real SGLang frontend:

    docker exec -e LD_PRELOAD= -u1458538:495 -w/workspace amx-a3b-bench taskset -c30 python research/kda_system/gpu_naive_port_v5_20261111/preflight.py
    docker exec -e LD_PRELOAD= -u1458538:495 -w/workspace amx-a3b-bench taskset -c30 python research/kda_system/gpu_naive_port_v5_20261111/validate_sglang_frontend.py

To attach the shared adapter in a new serving process, place this directory on PYTHONPATH and call sglang_runtime_v2.install() before creating KDA attention backends. AMX_KIMI_KDA_IMPL chooses gpu_naive (default), amx_C64 or amx_C32. Importing the module alone does not modify a server. CPU extend returns (output, None); state is committed in place. Speculative snapshots are rejected before writes.

## Results and new campaigns

Reports live in reports/kda_system/gpu_naive_port_v5_20261111. STATUS.md gives current accepted complete-core results and the API repair boundary. The completed benchmark contains20 unique geometry/core cells,3 independent repetitions each, frozen source/binary/flag receipts, raw latencies, A/A checks and service restoration.

The completed plan is immutable. A new accepted campaign needs a new output directory and newly frozen receipts; prepare_bench.py intentionally refuses to overwrite its existing plan. Preserve the original V2/V3/V4 audits and timings. Their portability repairs are already included in this baseline and are excluded from contribution.

The timed numerical core starts from projected QKV and activated gates. Complete-model/E2E clocks require their own measurements with this exact implementation. ServeGen entries provide request geometries, replayed with captured trained A3B activations.
