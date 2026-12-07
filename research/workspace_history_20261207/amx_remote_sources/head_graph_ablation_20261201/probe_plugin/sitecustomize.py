"""Opt-in A3B three-arm KDA ablation, using the existing MoE and pool route."""
import os
from pathlib import Path
import runpy
import sys

if os.environ.get("AMX_HEAD_ABLATION") == "1":
    root = Path("/workspace/research/kda_system")
    runpy.run_path(str(root / "cooperative_head_20261130/e2e/plugin/sitecustomize.py"))
    sys.path.insert(0, str(root / "head_graph_ablation_20261201"))
    import runtime_study
    runtime_study.install()
    import runtime_probe
    runtime_probe.install()
