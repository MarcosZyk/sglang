"""Selected A3B layer scale audit on top of the verified BF16 workspace path."""
import os
if os.environ.get("AMX_MOE_WORKSPACE_PROFILE") == "1":
    import profile_runtime
    profile_runtime.install()
