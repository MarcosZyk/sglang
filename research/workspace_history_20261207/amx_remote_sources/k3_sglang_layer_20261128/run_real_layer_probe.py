"""Launch the trained K3 layer0 through the native SGLang CPU serving path."""
import os
from pathlib import Path
import runpy

assert Path("/.dockerenv").exists()
os.environ["AMX_K3_LOAD_REAL_LAYER"] = "1"
os.environ.setdefault("AMX_K3_TOKENS", "1024")
runpy.run_path(str(Path(__file__).with_name("run_smoke.py")), run_name="__main__")
