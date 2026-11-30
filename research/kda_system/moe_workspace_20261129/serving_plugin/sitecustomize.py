"""Opt-in A3B serving with the GPU-flow KDA baseline and reusable BF16 MoE scratch."""
import os
from pathlib import Path
import sys

if os.environ.get("AMX_MOE_WORKSPACE_SERVING") == "1":
    root = Path("/workspace/research/kda_system")
    sys.path.insert(0, str(root / "gpu_graph_cpu_baseline_20261128"))
    import unified_runtime_baseline
    unified_runtime_baseline.install()
    sys.path.insert(0, str(root / "moe_workspace_20261129"))
    import runtime
    runtime.install()
