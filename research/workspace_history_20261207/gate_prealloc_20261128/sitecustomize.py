"""Opt-in SGLang loader for the preallocated-gate-and-norm unified KDA operator."""
import os
if os.environ.get("AMX_KDA_UNIFIED_PLUGIN") == "1":
    import unified_runtime_v4
    unified_runtime_v4.install()
