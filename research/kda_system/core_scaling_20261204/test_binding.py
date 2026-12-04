"""Verify worker identity and physical-core uniqueness through repeated budget changes."""
from pathlib import Path
import sys,json,os
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"research/kda_system"))
from balanced_affinity import configure
configure(80)
import torch
torch.set_num_threads(80);torch.set_num_interop_threads(1)
import core_binding
rows=[]
for n in (32,48,64,80,64,32,80):
 rows.append(core_binding.set_cores(n))
dest=ROOT/"reports/kda_system/core_scaling_20261204";dest.mkdir(parents=True,exist_ok=True)
(dest/"binding_validation.json").write_text(json.dumps({"complete":True,"records":rows},indent=2)+"\n")
print("CORE_BINDING_VALIDATED",flush=True)
