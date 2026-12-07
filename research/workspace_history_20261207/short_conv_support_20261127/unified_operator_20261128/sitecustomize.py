"""Opt-in SGLang loader for the unified CPU KDA operator."""
import os
if os.environ.get("AMX_KDA_UNIFIED_PLUGIN") == "1":
    import unified_runtime
    unified_runtime.install()
