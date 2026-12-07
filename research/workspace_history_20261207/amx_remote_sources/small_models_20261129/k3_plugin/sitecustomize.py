"""Opt-in K3 small one-layer CPU probe."""
import os
import sys
if os.environ.get("AMX_K3_SGLANG_LAYER_PROBE") == "1":
    sys.path.insert(0, "/workspace/research/kda_system/small_models_20261129")
    import k3_runtime
    k3_runtime.install()
