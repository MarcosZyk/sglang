"""Real A3B layer-1 MoE N-block sweep with the model-owned workspace."""
import contextvars
import functools
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

import torch

ROOT = Path("/workspace")
CONTROL = Path(os.environ["AMX_MOE_CHUNK_CONTROL"])
TRACE = Path(os.environ["AMX_MOE_CHUNK_TRACE"])
_LAYER = contextvars.ContextVar("chunk_tune_layer", default=None)
_DONE = set()
S1 = (1, 2, 3, 4, 6, 8)
S2 = (2, 4, 8, 12, 16, 24, 32)


def summarize(rows):
    out = {}
    for key in ("wall_ms", "cpp_ms", "gemm1_ms", "gemm2_ms", "reduce_ms"):
        xs = sorted(float(r[key]) for r in rows)
        out[key] = {
            "median": statistics.median(xs),
            "p25": xs[len(xs) // 4],
            "p75": xs[(3 * len(xs)) // 4],
            "min": xs[0],
            "max": xs[-1],
        }
    return out


def install():
    sys.path.insert(0, str(ROOT / "research/kda_system/gpu_graph_cpu_baseline_20261128"))
    import unified_runtime_baseline
    unified_runtime_baseline.install()
    sys.path.insert(0, str(ROOT / "research/kda_system/moe_workspace_20261129"))
    import runtime
    runtime.install()
    candidate_dispatch = torch.ops.sgl_kernel.fused_experts_cpu
    torch.ops.load_library(
        "/workspace/.cache/moe_chunk_tune_20261129/build/sgl_moe_chunk_tune_20261129.so"
    )
    tune_op = torch.ops.sgl_moe_chunk_tune.fused_experts_cpu

    from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
    original_forward_cpu = UnquantizedFusedMoEMethod.forward_cpu

    @functools.wraps(original_forward_cpu)
    def forward_cpu(self, layer, dispatch_output):
        token = _LAYER.set(getattr(layer, "layer_id", None))
        try:
            return original_forward_cpu(self, layer, dispatch_output)
        finally:
            _LAYER.reset(token)

    UnquantizedFusedMoEMethod.forward_cpu = forward_cpu

    def hook(*args, **kwargs):
        ctrl = json.loads(CONTROL.read_text())
        if ctrl.get("phase") != "tune" or _LAYER.get() != 1:
            return candidate_dispatch(*args, **kwargs)
        key = (ctrl["case_id"], ctrl["tokens"])
        if key in _DONE:
            return candidate_dispatch(*args, **kwargs)
        _DONE.add(key)
        if kwargs or len(args) != 18:
            raise RuntimeError("Expected A3B 18-argument routed MoE call")
        x, w1, w2, weights, ids = args[:5]
        if (x.dtype != torch.bfloat16 or weights.dtype != torch.float32
                or ids.dtype != torch.int32 or int(args[6]) != 0
                or args[5] or not args[16]):
            raise RuntimeError("Expected packed BF16, FP32 weights and int32 IDs")
        arena = runtime._ACTIVE.get()
        if arena is None:
            raise RuntimeError("Missing model-owned workspace")
        actual = candidate_dispatch(*args)
        # The tuned implementation returns a fresh output. The scratch is shared
        # sequentially, matching the serving forward's ownership contract.
        def call(config):
            start = time.perf_counter_ns()
            out, times = tune_op(
                *args, arena.ids, arena.data, True, int(config[0]), int(config[1])
            )
            wall_ms = (time.perf_counter_ns() - start) / 1e6
            t = times.tolist()
            return out, {
                "wall_ms": wall_ms, "cpp_ms": t[8],
                "gemm1_ms": t[3], "gemm2_ms": t[4], "reduce_ms": t[5],
            }

        configs = [(0, 0)] + [(c, 0) for c in S1] + [(0, c) for c in S2]
        checks = {}
        for c in configs:
            out, _ = call(c)
            equal = bool(torch.equal(actual, out))
            checks[str(c)] = equal
            if not equal:
                raise AssertionError(f"Chunk {c} changed MoE output")
        for c in configs:
            call(c)
            call(c)
        samples = {str(c): [] for c in configs}
        rng = random.Random(20261129 + int(x.shape[0]))
        for _ in range(12):
            order = configs[1:].copy()
            rng.shuffle(order)
            for c in [(0, 0)] + order + [(0, 0)]:
                _, row = call(c)
                samples[str(c)].append(row)
        summary = {str(c): summarize(samples[str(c)]) for c in configs}
        # Pick one-stage candidates by their respective stage clock, then
        # check the combined configuration against default in alternation.
        best1 = min(S1, key=lambda c: summary[str((c, 0))]["gemm1_ms"]["median"])
        best2 = min(S2, key=lambda c: summary[str((0, c))]["gemm2_ms"]["median"])
        combinations = list(dict.fromkeys([
            (best1, best2), (best1, 0), (0, best2), (3, 16)
        ]))
        for c in combinations:
            if c not in configs:
                out, _ = call(c)
                checks[str(c)] = bool(torch.equal(actual, out))
                if not checks[str(c)]:
                    raise AssertionError(f"Combined chunk {c} changed MoE output")
            call(c)
            call(c)
        paired = {str(c): [] for c in [(0, 0)] + combinations}
        for i in range(20):
            _, row = call((0, 0))
            paired[str((0, 0))].append(row)
            for c in (combinations if i % 2 == 0 else list(reversed(combinations))):
                _, row = call(c)
                paired[str(c)].append(row)
            _, row = call((0, 0))
            paired[str((0, 0))].append(row)
        record = {
            "control": ctrl,
            "layer_id": int(_LAYER.get()),
            "shapes": {"x": list(x.shape), "w1": list(w1.shape),
                       "w2": list(w2.shape), "topk": list(ids.shape)},
            "dtypes": {"x": str(x.dtype), "weights": str(weights.dtype),
                       "ids": str(ids.dtype)},
            "unique_experts": int(torch.unique(ids).numel()),
            "workspace_ptrs": [arena.ids_ptr, arena.data_ptr],
            "checks": checks,
            "sweep": summary,
            "sweep_samples": samples,
            "chosen_stage_chunks": [best1, best2],
            "paired": {str(c): summarize(paired[str(c)])
                       for c in [(0, 0)] + combinations},
            "paired_samples": paired,
        }
        with TRACE.open("a") as stream:
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
        print("MOE_CHUNK_TUNE_DONE", key, best1, best2, flush=True)
        return actual

    torch.ops.sgl_kernel.fused_experts_cpu = hook
    print("A3B MoE chunk-tune probe installed", flush=True)
