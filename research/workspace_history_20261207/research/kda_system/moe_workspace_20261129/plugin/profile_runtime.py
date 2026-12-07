"""Combine the existing selected-layer KDA profiler with the MoE A/B hook."""
import importlib.util
from pathlib import Path

BASE = Path("/workspace/research/kda_system/gpu_graph_cpu_baseline_20261128/profile_plugin/profile_runtime.py")
_spec = importlib.util.spec_from_file_location("_moe_workspace_base_profile", BASE)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)


def install():
    _base.install()
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    import runtime

    def selected_record():
        if _base._ACTIVE_ATTN.get() is None:
            return None
        return _base._CURRENT.get()

    runtime.install(trace_sink=selected_record)
    print("A3B selected-layer MoE workspace profile installed", flush=True)
