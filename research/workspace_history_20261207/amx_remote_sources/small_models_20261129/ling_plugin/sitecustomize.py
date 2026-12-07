"""Opt-in Ling 3.0 tiny FP8 KDA layer profile."""
import os
import sys
if os.environ.get("AMX_LING_KDA_PROBE") == "1":
    sys.path.insert(0, "/workspace/research/kda_system/small_models_20261129")
    import ling_profile_runtime
    ling_profile_runtime.install()
