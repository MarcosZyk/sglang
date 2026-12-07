"""Current serving hooks with an opt-in balanced-owner prefill graph."""
import runpy
from pathlib import Path
ROOT=Path("/workspace");HERE=ROOT/"research/kda_system/priority_checks_20261207"
runpy.run_path(str(HERE.parent/"paper_clean_20261207/plugin/sitecustomize.py"))
import torch
torch.ops.load_library(str(ROOT/".cache/torch_extensions/kda_paper_balanced_20261207/kda_paper_balanced_20261207.so"))
old=torch.ops.kda_paper_clean;new=torch.ops.kda_paper_balanced_20261207
old.forward=new.forward;old.clocks=new.clocks;old.growth=new.growth;old.reserve_forward_workspace=new.reserve_forward_workspace
torch.ops.kda_graph_ab_v2.reserve_forward_workspace=new.reserve_forward_workspace
print("PRIORITY_BALANCED_HEAD_OWNERS_READY",flush=True)
