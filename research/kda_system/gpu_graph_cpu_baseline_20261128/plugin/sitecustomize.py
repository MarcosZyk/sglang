"""Opt-in SGLang loader for the GPU-dataflow CPU baseline."""
import os
import sys
if os.environ.get("AMX_KDA_GPU_GRAPH_BASELINE") == "1":
    sys.path.insert(0, "/workspace/research/kda_system/gpu_graph_cpu_baseline_20261128")
    import unified_runtime_baseline
    unified_runtime_baseline.install()
