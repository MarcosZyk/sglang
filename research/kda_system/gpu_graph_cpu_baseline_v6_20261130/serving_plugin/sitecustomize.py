"""Install the V6 A3B baseline and bounded workspaces for ordinary serving."""
import os
import sys

if os.environ.get("AMX_KDA_V6_SERVING") == "1":
    sys.path.insert(0, "/workspace/research/kda_system/allocator_reuse_20261129/pool_plugin")
    import pool_runtime
    pool_runtime.install_allocator()
    sys.path.insert(0, "/workspace/research/kda_system/gpu_graph_cpu_baseline_v6_20261130/serving_plugin")
    import serving_runtime
    serving_runtime.install()
