import os,runpy,sys
from pathlib import Path
if os.environ.get("AMX_PAPER_CLEAN")=="1":
 here=Path("/workspace/research/kda_system/paper_clean_20261207")
 runpy.run_path(str(here/"plugin/sitecustomize.py"))
 sys.path.insert(0,str(here))
 import detail_hooks
 detail_hooks.install()
