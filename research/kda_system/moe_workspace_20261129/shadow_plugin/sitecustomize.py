"""Opt-in real-serving MoE shadow correctness check."""
import os
if os.environ.get("AMX_MOE_WORKSPACE_SHADOW") == "1":
    import shadow_runtime
    shadow_runtime.install()
