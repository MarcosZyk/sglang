"""Opt-in, selected-layer profiler on the production unified KDA path."""
import os
if os.environ.get("AMX_KDA_LAYER_PROFILE") == "1":
    import profile_runtime
    profile_runtime.install()
