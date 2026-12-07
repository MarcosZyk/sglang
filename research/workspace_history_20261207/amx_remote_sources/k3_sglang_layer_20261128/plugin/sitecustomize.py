"""Opt-in SGLang K3 one-layer CPU integration probe."""
import os
import sys

if os.environ.get("AMX_K3_SGLANG_LAYER_PROBE") == "1":
    sys.path.insert(0, "/workspace/research/kda_system/k3_sglang_layer_20261128")
    import k3_runtime
    k3_runtime.install()
