"""Install the bounded pool before SGLang import, then the V6 layer profiler."""
import os
import sys

if os.environ.get("AMX_KDA_LAYER_PROFILE") == "1":
    sys.path.insert(
        0, "/workspace/research/kda_system/allocator_reuse_20261129/pool_plugin"
    )
    import pool_runtime
    pool_runtime.install_allocator()
    sys.path.insert(
        0, "/workspace/research/kda_system/gpu_graph_cpu_baseline_v6_20261130/profile_plugin"
    )
    import profile_runtime
    profile_runtime.install()
