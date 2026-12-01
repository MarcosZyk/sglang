"""Paired complete C++ KDA operator replay on one real A3B layer1 4K capture."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import random
import statistics
import sys
import time

assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
parser=argparse.ArgumentParser()
parser.add_argument("--trace",type=Path,required=True)
parser.add_argument("--out",type=Path,required=True)
parser.add_argument("--seed",type=int,required=True)
parser.add_argument("--rounds",type=int,default=24)
args=parser.parse_args()
sys.path.insert(0,str(ROOT/"research/kda_system"))
from balanced_affinity import configure,verify
cpus=configure(64)
import torch
torch.set_grad_enabled(False)
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
for rel in (
    ".cache/torch_extensions/kda_short_conv_fused_v2_20261128/kda_short_conv_fused_v2_20261128.so",
    ".cache/torch_extensions/kda_cache_vecnorm_20261201/kda_cache_vecnorm.so",
    ".cache/torch_extensions/kda_cache_team_only_e2e_20261201/kda_cache_team_only_e2e_20261201.so",
    ".cache/torch_extensions/kda_cache_fused_gate_20261201/kda_cache_fused_gate_20261201.so",
    ".cache/torch_extensions/kda_graph_fused_e2e_20261201/kda_graph_fused_e2e_20261201.so",
):
    torch.ops.load_library(str(ROOT/rel))
data=torch.load(args.trace,weights_only=False)
needed=("mixed_qkv","raw_gate","raw_beta","raw_norm_gate",
        "conv_weight","initial_conv_state","initial_state",
        "idx","cu","prefix","A_log","dt_bias")
assert all(x in data for x in needed)
mixed=data["mixed_qkv"]
T,H=data["q"].shape[:2]
assert T==4096 and H==32 and mixed.shape==(T,3*H*128)
assert int(data["cu"][-1])==T
torch.ops.kda_graph_fused_e2e.reserve_forward_workspace(mixed,T,H)
arms={"F1a":2,"F1b":2,"F3":3}
conv_states={name:data["initial_conv_state"].clone() for name in arms}
kda_states={name:data["initial_state"].clone() for name in arms}
def call(name):
    conv=conv_states[name]
    state=kda_states[name]
    conv.copy_(data["initial_conv_state"])
    state.copy_(data["initial_state"])
    out,times=torch.ops.kda_graph_fused_e2e.forward(
        mixed,data["raw_gate"],data["raw_beta"],data["raw_norm_gate"],
        data["conv_weight"],data["conv_bias"],data["A_log"],data["dt_bias"],
        data["norm_weight"],data["norm_bias"],conv,state,
        data["idx"],data["cu"],data["prefix"],
        data["lower_bound"],data["norm_eps"],False,arms[name],False)
    assert times is None
    return out,conv,state

def metric(a,b):
    delta=a.float()-b.float()
    denom=b.float().square().mean().sqrt().clamp_min(1e-12)
    return {"bitwise":bool(torch.equal(a,b)),
            "max_abs":float(delta.abs().max()),
            "normalized_rms":float(delta.square().mean().sqrt()/denom)}
ref_out,ref_conv,ref_state=call("F1a")
correctness={}
for name in arms:
    out,conv,state=call(name)
    correctness[name]={
        "output":metric(out,ref_out),
        "conv_state":metric(conv,ref_conv),
        "kda_state":metric(state,ref_state),
        "finite":bool(torch.isfinite(out).all() and torch.isfinite(state).all()),
    }
    print("FULL_PARITY_ARM",name,json.dumps(correctness[name]),flush=True)
    assert correctness[name]["finite"]
    assert correctness[name]["conv_state"]["bitwise"]
    # Output gated norm can turn sub-ULP alpha differences into one BF16 step.
    assert correctness[name]["output"]["normalized_rms"]<3e-4
    assert correctness[name]["output"]["max_abs"]<=5e-4
    assert correctness[name]["kda_state"]["normalized_rms"]<5e-5
print("FUSED_FULL_OPERATOR_PARITY",json.dumps(correctness),flush=True)
for _ in range(4):
    for name in arms:
        call(name)
rng=random.Random(args.seed)
rounds=[]
for i in range(args.rounds):
    order=list(arms)
    rng.shuffle(order)
    row={"round":i,"order":order,"ms":{}}
    for name in order:
        conv=conv_states[name]
        state=kda_states[name]
        conv.copy_(data["initial_conv_state"])
        state.copy_(data["initial_state"])
        start=time.perf_counter_ns()
        out,times=torch.ops.kda_graph_fused_e2e.forward(
            mixed,data["raw_gate"],data["raw_beta"],data["raw_norm_gate"],
            data["conv_weight"],data["conv_bias"],data["A_log"],data["dt_bias"],
            data["norm_weight"],data["norm_bias"],conv,state,
            data["idx"],data["cu"],data["prefix"],
            data["lower_bound"],data["norm_eps"],False,arms[name],False)
        row["ms"][name]=(time.perf_counter_ns()-start)/1e6
        assert times is None
    rounds.append(row)
    if i%6==0:
        print("FUSED_FULL_OPERATOR_ROUND",i,json.dumps(row["ms"]),flush=True)
base=[(r["ms"]["F1a"]+r["ms"]["F1b"])/2 for r in rounds]
result={
    "complete":True,
    "utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "seed":args.seed,"rounds":rounds,
    "trace":str(args.trace),
    "trace_sha256":hashlib.sha256(args.trace.read_bytes()).hexdigest(),
    "length":T,"heads":H,"correctness":correctness,
    "baseline_ms":statistics.median(base),
    "candidate_ms":statistics.median([r["ms"]["F3"] for r in rounds]),
    "paired_speedup":statistics.median([a/r["ms"]["F3"] for a,r in zip(base,rounds)]),
    "AA":statistics.median([r["ms"]["F1a"]/r["ms"]["F1b"] for r in rounds]),
    "AA_abs_percent":statistics.median([
        abs(r["ms"]["F1a"]/r["ms"]["F1b"]-1)*100 for r in rounds]),
    "affinity":verify(64,cpus),
}
args.out.parent.mkdir(parents=True,exist_ok=True)
args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
print("FUSED_FULL_OPERATOR_BENCH_COMPLETE",args.out,
      result["baseline_ms"],result["candidate_ms"],result["paired_speedup"],
      result["AA"],result["AA_abs_percent"],flush=True)
