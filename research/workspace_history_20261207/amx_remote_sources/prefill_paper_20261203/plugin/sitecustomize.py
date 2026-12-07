"""Explicit research opt-in; existing MoE/pool and frozen KDA kernels."""
import os,runpy,sys
from pathlib import Path
if os.environ.get("AMX_PAPER_PREFILL")=="1":
 root=Path("/workspace/research/kda_system")
 runpy.run_path(str(root/"cooperative_head_20261130/e2e/plugin/sitecustomize.py"))
 sys.path.insert(0,str(root/"prefill_paper_20261203"))
 import paper_runtime
 paper_runtime.install()
