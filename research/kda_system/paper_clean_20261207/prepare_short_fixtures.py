"""Derive tiny serving-startup fixtures from the frozen trained 8K capture."""
from pathlib import Path
import torch
assert Path("/.dockerenv").exists()
torch.set_num_threads(1)
src=Path("/workspace/reports/kda_system/prefill_paper_20261203/captures/L8192.pt")
original=torch.load(src,weights_only=False)["args"]
out=Path("/workspace/reports/kda_system/paper_clean_20261207/preflight_short")
out.mkdir(parents=True,exist_ok=True)
for T in (1,6,16,17,128):
 values=list(original)
 for i in (0,1,2,3):values[i]=values[i][:T].clone()
 slot=int(values[12][0])
 values[10]=values[10][slot:slot+1].clone();values[11]=values[11][slot:slot+1].clone()
 values[12]=torch.tensor([0],dtype=values[12].dtype)
 values[13]=torch.tensor([0,T],dtype=values[13].dtype)
 values[14]=torch.tensor([0],dtype=values[14].dtype)
 torch.save({"args":values},out/f"T{T}.pt")
print("SHORT_FIXTURES_COMPLETE",flush=True)
