"""Opt-in A3B selected-layer A/B profiler for reusable MoE scratch."""
import os
if os.environ.get("AMX_MOE_WORKSPACE_PROFILE") == "1":
    import profile_runtime
    profile_runtime.install()
