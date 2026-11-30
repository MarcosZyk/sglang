"""Measure V7 GPU-flow subphases on the trained A3B 4K core trace."""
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
ROOT=Path("/workspace")
HERE=Path(__file__).resolve().parent
TRACE=ROOT/"reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
OUT=ROOT/"reports/kda_system/gpu_cost_detail_20261130"
OUT.mkdir(parents=True,exist_ok=True)
parser=argparse.ArgumentParser()
parser.add_argument("--rep",type=int,required=True)
args=parser.parse_args()
DEST=OUT/f"detail_rep{args.rep}.json"
assert not DEST.exists(),DEST
sys.path.insert(0,str(ROOT/"research/kda_system"))
from balanced_affinity import configure,verify
cpus=configure(64)
import torch
torch.set_grad_enabled(False)
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
normal=ROOT/".cache/torch_extensions/kda_gpu_port_v7_20261201/kda_gpu_port_v7.so"
detail=ROOT/".cache/torch_extensions/kda_gpu_port_v7_detail_20261130/kda_gpu_port_v7_detail.so"
pool_so=ROOT/".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so"
for path in (normal,detail):
    torch.ops.load_library(str(path))
spec=importlib.util.spec_from_file_location("cpu_activation_pool_20261129",pool_so)
pool=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pool)
assert pool.install(1<<20,512<<20)
raw=torch.load(TRACE,weights_only=True)
q,k,v=(raw[name].contiguous() for name in ("q","k","v"))
g=raw["g"].float().contiguous()
beta=raw["beta"].float().contiguous()
assert q.shape==k.shape==v.shape==g.shape==(4096,32,128)
assert beta.shape==(4096,32)
prefix=g.view(64,64,32,128).cumsum(1).view_as(g).contiguous()
state=torch.empty((1,32,128,128),dtype=torch.float32)
initial=torch.zeros_like(state)
idx=torch.tensor([0],dtype=torch.int32)
cu=torch.tensor([0,4096],dtype=torch.int32)
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def call(arm,profile):
    ns=torch.ops.kda_gpu_port_v7_detail if arm=="detail" else torch.ops.kda_gpu_port_v7
    return ns.core_prefill_prefix(q,k,v,prefix,beta,state,idx,cu,64,True,False,profile)
def eq(a,b):
    return bool(torch.equal(a,b))
validation={}
for case in ("zero","continued"):
    if case=="continued":
        torch.manual_seed(1207)
        initial.copy_(torch.randn_like(initial).mul_(0.01))
    state.copy_(initial);base=call("base",False)[0].clone();base_state=state.clone()
    for arm in ("base","detail"):
        for prof in (False,True):
            state.copy_(initial)
            out=call(arm,prof)[0]
            validation[f"{case}:{arm}:{prof}"]=dict(
                output_bitwise=eq(out,base),state_bitwise=eq(state,base_state))
            assert all(validation[f"{case}:{arm}:{prof}"].values())
initial.zero_()
assert pool.reserve(q.numel()*q.element_size(),6)
pool.activate()
for arm in ("base","detail"):
    for _ in range(4):
        state.copy_(initial)
        call(arm,True)

def sample(arm):
    state.copy_(initial)
    u0=resource.getrusage(resource.RUSAGE_SELF)
    cpu0=time.process_time_ns()
    wall0=time.perf_counter_ns()
    result=call(arm,True)
    wall1=time.perf_counter_ns()
    cpu1=time.process_time_ns()
    u1=resource.getrusage(resource.RUSAGE_SELF)
    phases=[float(x)*1000 for x in result[2].tolist()]
    assert len(phases)==8
    row=dict(arm=arm,envelope_ms=(wall1-wall0)/1e6,
             process_cpu_ms=(cpu1-cpu0)/1e6,
             minor_faults=u1.ru_minflt-u0.ru_minflt,
             phases_ms=phases)
    if arm=="detail":
        payload=torch.ops.kda_gpu_port_v7_detail.get_detail()
        assert payload.dim()==3 and payload.shape[0]==4 and payload.shape[2]==6
        row["subphase_s"]=payload.tolist()
    del result
    return row
rng=random.Random(20261204+args.rep)
record=dict(complete=False,rep=args.rep,
            utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            observer_only=True,
            workload=dict(model="trained A3B layer0 trace",B=1,T=4096,H=32,D=128,
                          chunk=64,threads=64,initial_state="zero",small_grid=False),
            stage_names=("q_norm","k_norm","prefix","diagonal",
                         "inter_coeff_inverse","uz_kend","state_update","readout"),
            detail_names=(("coefficients","full_inverse"),
                          ("recompute_operands","U_gemm_store","Z_gemm_store","Kend"),
                          ("snapshot_write","state_pack","prediction_gemm",
                           "delta","decay","state_update_gemm"),
                          ("qg_prepare","snapshot_read_pack","incoming_readout_gemm",
                           "delta_readout_gemm","output_store")),
            source_sha256=sha(__file__),
            binaries_sha256={str(x.relative_to(ROOT)):sha(x) for x in (normal,detail,pool_so)},
            trace_sha256=sha(TRACE),affinity=verify(64,cpus),
            validation=validation,pool_before=dict(pool.stats()),windows=[])
for window in range(10):
    order=["base","base","detail","detail"]
    rng.shuffle(order)
    calls=[sample(arm) for arm in order]
    record["windows"].append(dict(index=window,order=order,calls=calls))
    DEST.write_text(json.dumps(record,indent=2)+"\n")
    print("DETAIL_WINDOW",args.rep,window,
          *(f"{x['arm']}:{x['envelope_ms']:.3f}" for x in calls),flush=True)
pool.deactivate()
record["pool_after"]=dict(pool.stats())
record["last_affinity"]=verify(64,cpus)
record["complete"]=True
record["finished_utc"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
DEST.write_text(json.dumps(record,indent=2)+"\n")
print("DETAIL_COMPLETE",DEST,flush=True)
