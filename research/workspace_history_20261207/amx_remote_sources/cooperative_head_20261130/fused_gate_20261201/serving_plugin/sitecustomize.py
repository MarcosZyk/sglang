"""Opt-in isolated SGLang route for full-operator fused gate A/B."""
import os
from pathlib import Path
import runpy
import sys

if os.environ.get("AMX_FUSED_GATE_E2E")=="1":
    runpy.run_path(
        "/workspace/research/kda_system/cooperative_head_20261130/e2e/plugin/sitecustomize.py"
    )
    sys.path.insert(
        0,"/workspace/research/kda_system/cooperative_head_20261130/fused_gate_20261201"
    )
    import runtime_fused
    runtime_fused.install()
