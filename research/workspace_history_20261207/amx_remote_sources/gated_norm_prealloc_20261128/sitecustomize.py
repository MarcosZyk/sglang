"""Opt-in SGLang loader for the preallocated-norm unified KDA operator."""
import os
if os.environ.get("AMX_KDA_UNIFIED_PLUGIN") == "1":
    import unified_runtime_v3
    unified_runtime_v3.install()
