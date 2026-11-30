"""A/A negative control for same-domain versus partner-domain two-core teams."""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import random
import resource
import sys
import time

assert Path("/.dockerenv").exists()
parser=argparse.ArgumentParser()
parser.add_argument("--rep",type=int,required=True)
args=parser.parse_args()
ROOT=Path("/workspace")
HERE=Path(__file__).resolve().parent
OUT=ROOT/"reports/kda_system/cooperative_head_20261130"
DEST=OUT/f"partner_rep{args.rep}.json"
assert not DEST.exists(),DEST
sys.path.insert(0,str(ROOT/"research/kda_system"))
from balanced_affinity import configure,verify
cpus=configure(64)
import torch
torch.set_grad_enabled(False)
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
main=ROOT/".cache/torch_extensions/kda_cache_team_20261130/kda_cache_team_experiment.so"
partner=ROOT/".cache/torch_extensions/kda_cache_partner_20261130/kda_cache_partner_experiment.so"
torch.ops.load_library(str(main));torch.ops.load_library(str(partner))
pool_so=ROOT/".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so"
spec=importlib.util.spec_from_file_location("cpu_activation_pool_20261129",pool_so)
pool=importlib.util.module_from_spec(spec);spec.loader.exec_module(pool)
assert pool.install(1<<20,512<<20)
trace=ROOT/"reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
raw=torch.load(trace,weights_only=True)
q,k,v=(raw[name].contiguous() for name in ("q","k","v"))
g=raw["g"].float().contiguous();beta=raw["beta"].float().contiguous()
idx=torch.tensor([0],dtype=torch.int32);cu=torch.tensor([0,4096],dtype=torch.int32)
state=torch.empty((1,32,128,128),dtype=torch.float32)
initial=torch.zeros_like(state)
assert pool.reserve(q.numel()*q.element_size(),6)
pool.activate()
def call(name,profile=False):
    ns=torch.ops.kda_cache_team if name=="same" else torch.ops.kda_cache_team_partner
    op=ns.profile_prefill if profile else ns.prefill
    return op(q,k,v,g,beta,state,idx,cu,32,2,8,0,0,0,True)
state.copy_(initial);ref=torch.ops.kda_cache_vecnorm.reference(
    q,k,v,g,beta,state,idx,cu,32,8,447)[0].clone();ref_state=state.clone()
validation={};maps={}
for name in ("same","partner"):
    state.copy_(initial)
    output,_,workers=call(name,True)
    validation[name]=dict(output_bitwise=bool(torch.equal(output,ref)),
                          state_bitwise=bool(torch.equal(state,ref_state)))
    assert all(validation[name].values())
    workers=workers.tolist()
    teams={}
    for tid,row in enumerate(workers):
        team=int(row[2])
        if team>=0:teams.setdefault(team,[]).append(dict(
            tid=tid,cpu=int(row[0]),domain=int(row[1]),rank=int(row[3]),
            affinity_count=int(row[8])))
    assert len(teams)==32 and all(len(p)==2 for p in teams.values())
    maps[name]=dict(teams=teams,
                    same_domain=sum(len({v["domain"] for v in p})==1 for p in teams.values()))
for name in ("same","partner"):
    for _ in range(4):state.copy_(initial);call(name)
rng=random.Random(12971+args.rep)
windows=[]
def sample(name):
    state.copy_(initial)
    u0=resource.getrusage(resource.RUSAGE_SELF)
    c0=time.process_time_ns();w0=time.perf_counter_ns()
    output=call(name)
    w1=time.perf_counter_ns();c1=time.process_time_ns()
    u1=resource.getrusage(resource.RUSAGE_SELF)
    del output
    return dict(arm=name,wall_ms=(w1-w0)/1e6,
                cpu_ms=(c1-c0)/1e6,minor_faults=u1.ru_minflt-u0.ru_minflt)
for window in range(12):
    order=["same","same","partner","partner"]
    rng.shuffle(order)
    calls=[sample(x) for x in order]
    windows.append(dict(index=window,order=order,calls=calls))
    print("PAIR_WINDOW",args.rep,window,
          *(f"{x['arm']}:{x['wall_ms']:.3f}" for x in calls),flush=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
result=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            rep=args.rep,binaries_sha256={str(p.relative_to(ROOT)):sha(p) for p in (main,partner)},
            trace_sha256=sha(trace),affinity=verify(64,cpus),
            validation=validation,mapping=maps,windows=windows)
DEST.write_text(json.dumps(result,indent=2)+"\n")
pool.deactivate()
print("PAIR_COMPLETE",DEST,flush=True)
