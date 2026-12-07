"""Stress team-buffer reuse and repeated nonzero-state continuation."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import sys

assert Path("/.dockerenv").exists()
parser=argparse.ArgumentParser()
parser.add_argument("--rep",type=int,required=True)
args=parser.parse_args()
ROOT=Path("/workspace")
OUT=ROOT/"reports/kda_system/cooperative_head_20261130"
DEST=OUT/f"stress_rep{args.rep}.json"
assert not DEST.exists(),DEST
sys.path.insert(0,str(ROOT/"research/kda_system"))
from balanced_affinity import configure,verify
cpus=configure(64)
import torch
torch.set_grad_enabled(False)
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
binary=ROOT/".cache/torch_extensions/kda_cache_team_20261130/kda_cache_team_experiment.so"
torch.ops.load_library(str(binary))
trace=ROOT/"reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
raw=torch.load(trace,weights_only=True)
src={name:raw[name].contiguous() for name in ("q","k","v")}
src["g"]=raw["g"].float().contiguous()
src["beta"]=raw["beta"].float().contiguous()
cases=(
    ("b1_4k_w8",[4096],[0],8,100),
    ("b1_4k_w1",[4096],[0],1,40),
    ("b1_8192_w8",[8192],[0],8,25),
    ("b2_ragged_w8",[4096,2049],[0,1],8,25),
    ("b4_tail_invalid_w8",[33,0,127,17],[0,1,-1,3],8,25),
)
counts={}
for case,lengths,slots,window,repeats in cases:
    values={}
    for key,data in src.items():
        parts=[]
        for L in lengths:
            if L:
                shape=(2,1,1) if data.dim()==3 else (2,1)
                parts.append(data.repeat(shape)[:L].contiguous())
        values[key]=torch.cat(parts,dim=0) if parts else data[:0]
    idx=torch.tensor(slots,dtype=torch.int32)
    cu=torch.tensor([0,*[sum(lengths[:i]) for i in range(1,len(lengths)+1)]],dtype=torch.int32)
    shape=(len(lengths),32,128,128)
    state_base=torch.empty(shape,dtype=torch.float32)
    state_team=torch.empty_like(state_base)
    for j in range(repeats):
        torch.manual_seed(930000+args.rep*10000+j)
        initial=torch.randn(shape,dtype=torch.float32).mul_(0.01)
        state_base.copy_(initial);state_team.copy_(initial)
        ref=torch.ops.kda_cache_vecnorm.reference(
            values["q"],values["k"],values["v"],values["g"],values["beta"],
            state_base,idx,cu,32,8,447)[0]
        got=torch.ops.kda_cache_team.prefill(
            values["q"],values["k"],values["v"],values["g"],values["beta"],
            state_team,idx,cu,32,2,window,0,0,0,True)[0]
        assert torch.equal(ref,got) and torch.equal(state_base,state_team),(
            case,j,float((ref.float()-got.float()).abs().max()),
            float((state_base-state_team).abs().max()))
        del initial,ref,got
    counts[case]=repeats
    print("STRESS_CASE",args.rep,case,repeats,flush=True)
# The next call consumes the state produced by the previous call, without resets.
q,k,v=(src[name] for name in ("q","k","v"))
g=src["g"];beta=src["beta"]
idx=torch.tensor([0],dtype=torch.int32);cu=torch.tensor([0,4096],dtype=torch.int32)
state_base=torch.zeros((1,32,128,128),dtype=torch.float32)
state_team=torch.zeros_like(state_base)
for j in range(16):
    ref=torch.ops.kda_cache_vecnorm.reference(
        q,k,v,g,beta,state_base,idx,cu,32,8,447)[0]
    got=torch.ops.kda_cache_team.prefill(
        q,k,v,g,beta,state_team,idx,cu,32,2,8,0,0,0,True)[0]
    assert torch.equal(ref,got) and torch.equal(state_base,state_team),("continuation",j)
    del ref,got
counts["b1_continuation_16x4k"]=16
result=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            rep=args.rep,counts=counts,total=sum(counts.values()),
            binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
            trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
            affinity=verify(64,cpus),all_output_and_state_bitwise=True)
DEST.write_text(json.dumps(result,indent=2)+"\n")
print("STRESS_COMPLETE",args.rep,result["total"],DEST,flush=True)
