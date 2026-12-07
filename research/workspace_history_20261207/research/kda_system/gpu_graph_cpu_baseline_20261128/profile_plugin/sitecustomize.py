"""Opt-in selected-layer profiler for the GPU-dataflow CPU baseline."""
import os
if os.environ.get("AMX_KDA_LAYER_PROFILE") == "1":
    import profile_runtime
    profile_runtime.install()
