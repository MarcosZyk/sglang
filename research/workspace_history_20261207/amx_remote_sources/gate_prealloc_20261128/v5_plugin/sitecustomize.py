"""Opt-in SGLang loader for fused-prefill-convolution unified KDA v5."""
import os
import sys
if os.environ.get("AMX_KDA_UNIFIED_PLUGIN") == "1":
    sys.path.insert(0, "/workspace/research/kda_system/gate_prealloc_20261128")
    import unified_runtime_v5
    unified_runtime_v5.install()
