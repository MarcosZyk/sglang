"""Opt-in selected A3B layer and MoE internal phase profiler."""
import os
if os.environ.get("AMX_MOE_WORKSPACE_BREAKDOWN") == "1":
    import profile_runtime
    profile_runtime.install()
