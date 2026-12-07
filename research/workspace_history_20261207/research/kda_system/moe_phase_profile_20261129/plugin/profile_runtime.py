"""Selected A3B layer profiler with an isolated, source-identical MoE timing op."""
import importlib.util
import os
from pathlib import Path
import time

import torch

BASE_RUNTIME = Path("/workspace/research/kda_system/gpu_graph_cpu_baseline_20261128/profile_plugin/profile_runtime.py")
LIB = Path("/workspace/.cache/moe_phase_profile_20261129/build/sgl_moe_phase_20261129.so")
_spec = importlib.util.spec_from_file_location("_a3b_baseline_profile_runtime", BASE_RUNTIME)
_baseline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_baseline)

PHASES = (
    "setup_and_init", "sort_and_align", "workspace_prepare",
    "gemm1_and_activation", "gemm2_and_route_weight", "topk_reduce",
    "dispatch_other", "operator_total", "cpp_wrapper_total",
)


def install():
    _baseline.install()
    if not LIB.is_file():
        raise RuntimeError(f"Missing isolated MoE phase library: {LIB}")
    torch.ops.load_library(str(LIB))
    original = torch.ops.sgl_kernel.fused_experts_cpu

    def measured(*args, **kwargs):
        record = _baseline._CURRENT.get()
        if record is None or _baseline._ACTIVE_ATTN.get() is None:
            return original(*args, **kwargs)
        if "moe_internal_ms" in record:
            raise RuntimeError("Selected layer invoked routed MoE more than once")
        start = time.perf_counter_ns()
        result, times = torch.ops.sgl_moe_phase.fused_experts_cpu(*args, **kwargs)
        record["moe_internal_ms"] = dict(zip(PHASES, times.tolist()))
        record["moe_profile_call_ms"] = (time.perf_counter_ns() - start) / 1e6
        return result

    torch.ops.sgl_kernel.fused_experts_cpu = measured
    print("A3B MoE phase op installed", flush=True)
