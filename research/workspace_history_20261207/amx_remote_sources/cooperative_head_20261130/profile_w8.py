"""Observer-only W8 team wait and worker-scope breakdown on A3B 4K."""
from pathlib import Path
import datetime
import hashlib
import importlib.util
import json
import statistics as st
import sys
import time
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
OUT=ROOT/"reports/kda_system/cooperative_head_20261130"
sys.path.insert(0,str(ROOT/"research/kda_system"))
from balanced_affinity import configure,verify
cpus=configure(64)
import torch
torch.set_grad_enabled(False);torch.set_num_threads(64);torch.set_num_interop_threads(1)
binary=ROOT/".cache/torch_extensions/kda_cache_team_20261130/kda_cache_team_experiment.so"
torch.ops.load_library(str(binary))
pool_so=ROOT/".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so"
spec=importlib.util.spec_from_file_location("cpu_activation_pool_20261129",pool_so)
pool=importlib.util.module_from_spec(spec);spec.loader.exec_module(pool)
assert pool.install(1<<20,512<<20)
trace=ROOT/"reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
raw=torch.load(trace,weights_only=True)
q,k,v=(raw[name].contiguous() for name in ("q","k","v"))
g=raw["g"].float().contiguous();beta=raw["beta"].float().contiguous()
idx=torch.tensor([0],dtype=torch.int32);cu=torch.tensor([0,4096],dtype=torch.int32)
state=torch.zeros((1,32,128,128),dtype=torch.float32)
assert pool.reserve(q.numel()*q.element_size(),6)
pool.activate()
for _ in range(3):
    state.zero_();torch.ops.kda_cache_team.prefill(q,k,v,g,beta,state,idx,cu,32,2,8,0,0,0,True)
records=[]
for j in range(5):
    state.zero_()
    t0=time.perf_counter_ns()
    _,_,workers=torch.ops.kda_cache_team.profile_prefill(
        q,k,v,g,beta,state,idx,cu,32,2,8,0,0,0,True)
    t1=time.perf_counter_ns()
    rows=workers.tolist()
    active=[r for r in rows if r[2]>=0]
    records.append(dict(envelope_ms=(t1-t0)/1e6,
        owner_loop_max_ms=max(r[7] for r in active),
        prep_sum_ms=sum(r[4] for r in active),
        consume_sum_ms=sum(r[5] for r in active),
        wait_sum_ms=sum(r[6] for r in active),
        wait_fraction=sum(r[6] for r in active)/sum(r[7] for r in active),
        workers=rows))
result=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
    affinity=verify(64,cpus),records=records,
    median={name:st.median(r[name] for r in records) for name in
            ("envelope_ms","owner_loop_max_ms","prep_sum_ms",
             "consume_sum_ms","wait_sum_ms","wait_fraction")})
(OUT/"profile_w8.json").write_text(json.dumps(result,indent=2)+"\n")
pool.deactivate()
print("W8_PROFILE",result["median"],flush=True)
