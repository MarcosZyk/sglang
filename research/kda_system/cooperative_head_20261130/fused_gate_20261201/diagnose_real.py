"""Numerical diagnosis for the real A3B 4K raw gate capture."""
from pathlib import Path
import json
import math
import sys

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
TRACE = sorted((ROOT / "reports/kda_system/cooperative_head_20261130/fused_gate_20261201").glob("capture_*/raw_a3b_layer1_4096.pt"))[-1]
sys.path.insert(0, str(ROOT / "research/kda_system"))
from balanced_affinity import configure
configure(64)
import torch
torch.set_grad_enabled(False)
torch.set_num_threads(64)
for rel in (
    ".cache/torch_extensions/kda_cache_vecnorm_20261201/kda_cache_vecnorm.so",
    ".cache/torch_extensions/kda_cache_team_only_e2e_20261201/kda_cache_team_only_e2e_20261201.so",
    ".cache/torch_extensions/kda_cache_fused_gate_20261201/kda_cache_fused_gate_20261201.so",
    ".cache/torch_extensions/kda_gate_core_ab_20261201/kda_gate_core_ab_20261201.so",
):
    torch.ops.load_library(str(ROOT / rel))
x = torch.load(TRACE, weights_only=False)
q,k,v = (x[z] for z in ("q","k","v"))
raw,rb,A,db = x["raw_gate"],x["raw_beta"],x["A_log"].reshape(-1),x["dt_bias"]
state,idx,cu = x["initial_state"],x["idx"],x["cu"]
T,H=q.shape[:2]
def metric(a,b):
    aa,bb=a.float(),b.float()
    d=aa-bb
    rms=bb.square().mean().sqrt().clamp_min(1e-12)
    return {"bitwise":bool(torch.equal(a,b)),"nonzero":int(torch.count_nonzero(d)),
            "max_abs":float(d.abs().max()),"nrms":float(d.square().mean().sqrt()/rms)}
factor=A.float().reshape(1,H,1).exp()
value=raw.float().reshape(T,H,128)+db.float().reshape(1,H,128)
ref_gate=-factor*torch.nn.functional.softplus(value,beta=1,threshold=20)
ref_beta=rb.float().reshape(T,H).sigmoid()
ref_alpha=ref_gate.exp()
probe_alpha,probe_beta=torch.ops.kda_cache_fused_gate.probe(q,k,raw,rb,A,db,math.nan)
print("INPUT",json.dumps({"A_min":float(A.min()),"A_max":float(A.max()),
    "raw_min":float(raw.float().min()),"raw_max":float(raw.float().max()),
    "dt_min":float(db.min()),"dt_max":float(db.max()),
    "alpha_min":float(ref_alpha.min()),"alpha_max":float(ref_alpha.max())}),flush=True)
print("ACTIVATION",json.dumps({"alpha":metric(probe_alpha,ref_alpha),
    "beta":metric(probe_beta,ref_beta)}),flush=True)
mismatch=(probe_alpha!=ref_alpha)
bins=[0.,1e-30,1e-20,1e-10,1e-5,1e-2,0.5,1.01]
print("ALPHA_MISMATCH_BINS",[(bins[i],bins[i+1],int(((ref_alpha>=bins[i])&(ref_alpha<bins[i+1])&mismatch).sum()),int(((ref_alpha>=bins[i])&(ref_alpha<bins[i+1])).sum())) for i in range(len(bins)-1)],flush=True)
print("ALPHA_MISMATCH_HEADS",[int(mismatch[:,h,:].sum()) for h in range(H)],flush=True)
torch.ops.kda_gate_core_ab.reserve(q,T,H)
outputs={}
states={}
for arm in range(5):
    s=state.clone()
    out,ret=torch.ops.kda_gate_core_ab.forward(q,k,v,raw,rb,A,db,s,idx,cu,math.nan,arm,0)
    outputs[arm],states[arm]=out,s
for arm in range(5):
    print("ARM",arm,json.dumps({"output_F0":metric(outputs[arm],outputs[0]),
        "state_F0":metric(states[arm],states[0]),
        "output_F1":metric(outputs[arm],outputs[1]),
        "state_F1":metric(states[arm],states[1])}),flush=True)
