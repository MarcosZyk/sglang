"""Same-process randomized A/A/B timing for A3B trained layer0 core."""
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
p=argparse.ArgumentParser()
p.add_argument("--rep",type=int,required=True)
p.add_argument("--length",type=int,required=True,choices=[4096,6843,8192])
p.add_argument("--output-mode",type=int,default=0,choices=[0,1])
args=p.parse_args()
ROOT=Path("/workspace")
HERE=Path(__file__).resolve().parent
OUT=ROOT/"reports/kda_system/cooperative_head_20261130"
OUT.mkdir(parents=True,exist_ok=True)
DEST=OUT/f"bench_L{args.length}_out{args.output_mode}_rep{args.rep}.json"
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
pool_so=ROOT/".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so"
spec=importlib.util.spec_from_file_location("cpu_activation_pool_20261129",pool_so)
pool=importlib.util.module_from_spec(spec);spec.loader.exec_module(pool)
assert pool.install(1<<20,512<<20)
trace=ROOT/"reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
raw=torch.load(trace,weights_only=True)
def extend(src):
    if args.length<=4096:return src[:args.length].contiguous()
    return src.repeat((2,1,1) if src.dim()==3 else (2,1))[:args.length].contiguous()
q,k,v=[extend(raw[name]) for name in ("q","k","v")]
g=extend(raw["g"].float())
beta=extend(raw["beta"].float())
idx=torch.tensor([0],dtype=torch.int32)
cu=torch.tensor([0,args.length],dtype=torch.int32)
state=torch.empty((1,32,128,128),dtype=torch.float32)
initial=torch.zeros_like(state)
assert pool.reserve(q.numel()*q.element_size(),6)
pool.activate()
configs={
 "solo":(1,1,0,1),"rep2":(2,1,0,1),
 "team2w1":(2,1,0,0),"team2w2":(2,2,0,0),
 "team2w4":(2,4,0,0),"team2w8":(2,8,0,0),
 "global2w4":(2,4,1,0),"global2w8":(2,8,1,0),
}
def call(arm,profile=False):
    if arm=="base":
        assert not profile
        return torch.ops.kda_cache_vecnorm.reference_output(
            q,k,v,g,beta,state,idx,cu,32,8,447,args.output_mode)[0]
    pv,window,scope,prep_mode=configs[arm]
    op=torch.ops.kda_cache_team.profile_prefill if profile else torch.ops.kda_cache_team.prefill
    return op(q,k,v,g,beta,state,idx,cu,32,pv,window,scope,prep_mode,args.output_mode,True)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
state.copy_(initial)
ref=call("base").clone();ref_state=state.clone()
validation={}
for arm in configs:
    state.copy_(initial)
    out=call(arm)[0]
    validation[arm]=dict(output_bitwise=bool(torch.equal(out,ref)),
                         state_bitwise=bool(torch.equal(state,ref_state)))
    assert all(validation[arm].values()),(arm,validation[arm])
for arm in ["base",*configs]:
    for _ in range(3):
        state.copy_(initial);out=call(arm);del out
def sample(arm):
    state.copy_(initial)
    usage0=resource.getrusage(resource.RUSAGE_SELF)
    cpu0=time.process_time_ns();wall0=time.perf_counter_ns()
    result=call(arm)
    wall1=time.perf_counter_ns();cpu1=time.process_time_ns()
    usage1=resource.getrusage(resource.RUSAGE_SELF)
    del result
    return dict(arm=arm,wall_ms=(wall1-wall0)/1e6,
                process_cpu_ms=(cpu1-cpu0)/1e6,
                minor_faults=usage1.ru_minflt-usage0.ru_minflt)
rng=random.Random(20261130+args.rep*11+args.length+args.output_mode*100)
record=dict(complete=False,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            rep=args.rep,length=args.length,output_mode=args.output_mode,
            source_sha256=sha(HERE/"cooperative_head.inc"),
            binary_sha256=sha(binary),trace_sha256=sha(trace),
            affinity=verify(64,cpus),validation=validation,
            pool_before=dict(pool.stats()),windows=[],profile={})
for window in range(10):
    order=["base","base","rep2","rep2","team2w2","team2w2",
           "solo","team2w1","team2w4","team2w8","global2w4","global2w8"]
    rng.shuffle(order)
    calls=[sample(arm) for arm in order]
    record["windows"].append(dict(window=window,order=order,calls=calls))
    DEST.write_text(json.dumps(record,indent=2)+"\n")
    print("TEAM_WINDOW",args.rep,args.length,args.output_mode,window,
          *(f"{x['arm']}:{x['wall_ms']:.3f}" for x in calls),flush=True)
for arm in ("rep2","team2w2","team2w4","global2w4"):
    state.copy_(initial)
    output,_,workers=call(arm,profile=True)
    assert torch.equal(output,ref) and torch.equal(state,ref_state)
    record["profile"][arm]=workers.tolist()
pool.deactivate()
record["pool_after"]=dict(pool.stats())
record["last_affinity"]=verify(64,cpus)
record["complete"]=True
record["finished_utc"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
DEST.write_text(json.dumps(record,indent=2)+"\n")
print("TEAM_COMPLETE",DEST,flush=True)
