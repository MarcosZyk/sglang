"""Check V7 BF16 scale/store against frozen V6 for inference inputs."""
from pathlib import Path
import hashlib
import json
import math

assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
import torch
torch.set_grad_enabled(False)
torch.set_num_threads(32)
torch.set_num_interop_threads(1)
old=ROOT/".cache/torch_extensions/kda_gpu_port_v6_20261130/kda_gpu_port_v6_20261130.so"
new=ROOT/".cache/torch_extensions/kda_gpu_port_v7_20261201/kda_gpu_port_v7.so"
torch.ops.load_library(str(old))
torch.ops.load_library(str(new))

def prefix(g,cu):
    out=torch.empty_like(g)
    for n in range(cu.numel()-1):
        for start in range(int(cu[n]),int(cu[n+1]),64):
            end=min(start+64,int(cu[n+1]))
            out[start:end]=g[start:end].cumsum(0)
    return out

def error(a,b):
    diff=a.double()-b.double()
    return dict(bitwise=bool(torch.equal(a,b)),
                nrms=float(diff.square().mean().sqrt()/
                           b.double().square().mean().sqrt().clamp_min(1e-12)),
                max_abs=float(diff.abs().max()))

def check(name,q,k,v,g,beta,initial,idx,cu,safe,twice):
    pfx=prefix(g,cu)
    results={}
    for label,op in (("v6",torch.ops.kda_gpu_port_v6),
                     ("v7",torch.ops.kda_gpu_port_v7)):
        state=initial.clone()
        outs=[]
        for _ in range(2 if twice else 1):
            output,returned,_=op.core_prefill_prefix(
                q,k,v,pfx,beta,state,idx,cu,64,True,safe,False)
            assert returned.data_ptr()==state.data_ptr()
            outs.append(output.clone())
        results[label]=(outs,state)
    comparisons={}
    for i,(a,b) in enumerate(zip(results["v7"][0],results["v6"][0])):
        comparisons[f"output_{i}"]=error(a,b)
    comparisons["state"]=error(results["v7"][1],results["v6"][1])
    assert all(x["bitwise"] for x in comparisons.values()),(name,comparisons)
    return dict(name=name,lengths=(cu[1:]-cu[:-1]).tolist(),
                H=q.shape[1],safe=safe,twice=twice,checks=comparisons)

rows=[]
trace=ROOT/"reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
raw=torch.load(trace,weights_only=True)
q,k,v=(raw[x].contiguous() for x in ("q","k","v"))
g=raw["g"].float().contiguous();beta=raw["beta"].float().contiguous()
initial=torch.zeros((1,32,128,128),dtype=torch.float32)
rows.append(check("trained_A3B_2x4K",q,k,v,g,beta,initial,
                  torch.tensor([0],dtype=torch.int32),
                  torch.tensor([0,4096],dtype=torch.int32),False,True))
for name,lengths,H,safe,seed in (
    ("small_tail",[17],2,False,1),
    ("ragged_safe",[65,33],2,True,2),
    ("large_A3B",[513],32,False,3),
    ("large_safe",[513],32,True,4),
    ("multi_sequence",[65,1,127],4,False,5),
):
    torch.manual_seed(seed)
    T=sum(lengths)
    q=torch.randn(T,H,128,dtype=torch.bfloat16)
    k=torch.randn_like(q);v=torch.randn_like(q)*0.1
    raw_gate=torch.randn(T,H,128)
    g=-5*torch.sigmoid(raw_gate) if safe else -torch.nn.functional.softplus(raw_gate)
    beta=torch.sigmoid(torch.randn(T,H))
    initial=torch.randn(len(lengths)+2,H,128,128)*0.01
    idx=torch.arange(len(lengths),dtype=torch.int32)
    cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32)
    rows.append(check(name,q,k,v,g,beta,initial,idx,cu,safe,False))
receipt=dict(complete=True,rows=rows,
             source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
             old_binary_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),
             new_binary_sha256=hashlib.sha256(new.read_bytes()).hexdigest())
out=ROOT/"reports/kda_system/gpu_graph_cpu_baseline_v7_20261201"
out.mkdir(parents=True,exist_ok=True)
(out/"v7_validation.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("BASELINE_V7_VALIDATION_COMPLETE",len(rows),flush=True)
