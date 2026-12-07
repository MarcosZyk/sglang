"""Profile one trained K3 KDA layer in the native SGLang CPU serving path."""
import os
from pathlib import Path
import runpy

assert Path("/.dockerenv").exists()
os.environ["AMX_K3_LOAD_REAL_LAYER"] = "1"
os.environ["AMX_K3_TOKENS"] = "1024"
os.environ["AMX_K3_STAGE_PROFILE"] = "1"
os.environ["AMX_K3_PROFILE_OPS"] = "0"
os.environ["AMX_K3_CAPTURE_LAYER"] = "0"
os.environ["AMX_K3_WARMUPS"] = "2"
os.environ["AMX_K3_REPS"] = "6"
runpy.run_path(str(Path(__file__).with_name("run_smoke.py")), run_name="__main__")
