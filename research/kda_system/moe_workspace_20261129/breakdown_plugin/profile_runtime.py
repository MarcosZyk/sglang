"""A/B C++ phase clocks for the selected routed MoE, with full KDA layer clocks."""
import importlib.util
from pathlib import Path
import time
import torch

BASE = Path("/workspace/research/kda_system/gpu_graph_cpu_baseline_20261128/profile_plugin/profile_runtime.py")
LIB = Path("/workspace/.cache/moe_workspace_breakdown_20261129/build/sgl_moe_workspace_breakdown_20261129.so")
_spec = importlib.util.spec_from_file_location("_workspace_breakdown_base_profile", BASE)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
PHASES = (
    "setup_and_init", "sort_and_align", "workspace_prepare",
    "gemm1_and_activation", "gemm2_and_route_weight", "topk_reduce",
    "dispatch_other", "operator_total", "cpp_wrapper_total",
)


def install():
    _base.install()
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    import runtime

    def selected_record():
        return _base._CURRENT.get() if _base._ACTIVE_ATTN.get() is not None else None

    runtime.install(trace_sink=selected_record)
    if not LIB.is_file():
        raise RuntimeError(f"MoE breakdown library missing: {LIB}")
    torch.ops.load_library(str(LIB))
    normal_dispatch = torch.ops.sgl_kernel.fused_experts_cpu

    def breakdown_dispatch(*args, **kwargs):
        record = selected_record()
        if record is None:
            return normal_dispatch(*args, **kwargs)
        if kwargs or len(args) != 18 or "moe_internal_ms" in record:
            raise RuntimeError("Selected MoE breakdown expects one 18-argument call")
        arena = runtime._ACTIVE.get()
        if arena is None:
            raise RuntimeError("Selected MoE has no model-owned workspace")
        variant = runtime._VARIANT.get()
        reuse = variant in ("B", "candidate")
        if variant not in ("A1", "A2", "baseline", "B", "candidate"):
            raise RuntimeError(f"Unexpected MoE variant: {variant}")
        if reuse:
            x, w1, _w2, weights = args[:4]
            m, k = x.shape
            e, twice_n, _packed_k = w1.shape
            arena.check(m, k, twice_n // 2, e, weights.shape[1])
        start = time.perf_counter_ns()
        result, times = torch.ops.sgl_moe_workspace_breakdown.fused_experts_cpu(
            *args, arena.ids, arena.data, reuse
        )
        wall_ms = (time.perf_counter_ns() - start) / 1e6
        if reuse:
            arena.candidate_calls += 1
        values = times.tolist()
        record["moe_internal_ms"] = dict(zip(PHASES, values))
        record["moe_profile_call_ms"] = wall_ms
        record["moe_workspace"] = dict(
            variant=variant, op_wall_ms=wall_ms,
            ids_bytes=arena.ids.numel() * 4, data_bytes=arena.data.numel(),
            reserve_count=arena.reserve_count,
            candidate_calls=arena.candidate_calls,
            forward_calls=arena.forward_calls,
            ids_ptr=arena.ids_ptr, data_ptr=arena.data_ptr,
        )
        return result

    torch.ops.sgl_kernel.fused_experts_cpu = breakdown_dispatch
    print("A3B MoE workspace internal breakdown installed", flush=True)
