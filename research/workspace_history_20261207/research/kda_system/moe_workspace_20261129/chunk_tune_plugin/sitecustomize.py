"""Opt-in real A3B MoE chunk tuning."""
import os
if os.environ.get("AMX_MOE_CHUNK_TUNE") == "1":
    import probe_runtime
    probe_runtime.install()
