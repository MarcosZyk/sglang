"""Opt-in direct S3/T8 serving with the common current graph."""
import runpy
from pathlib import Path
ROOT=Path("/workspace");HERE=ROOT/"research/kda_system/priority_checks_20261207"
runpy.run_path(str(HERE.parent/"paper_clean_20261207/plugin/sitecustomize.py"))
import torch,runtime_clean
torch.ops.load_library(str(ROOT/".cache/torch_extensions/kda_paper_t8_20261207/kda_paper_t8_20261207.so"))
old=torch.ops.kda_paper_clean;new=torch.ops.kda_paper_t8_20261207
old.forward=new.forward;old.clocks=new.clocks;old.growth=new.growth;old.reserve_forward_workspace=new.reserve_forward_workspace
torch.ops.kda_graph_ab_v2.reserve_forward_workspace=new.reserve_forward_workspace
runtime_clean.VARIANTS["T8"]=7
print("PRIORITY_S3_T8_READY",flush=True)
