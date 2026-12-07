"""Opt-in A3B selected layer INT8 MoE A/B plugin."""
import os
if os.environ.get("AMX_KDA_LAYER_PROFILE") == "1":
    import profile_runtime
    profile_runtime.install()
