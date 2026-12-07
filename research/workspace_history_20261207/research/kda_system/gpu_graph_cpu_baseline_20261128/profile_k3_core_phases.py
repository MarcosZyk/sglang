"""Profile the frozen GPU-flow KDA core phases on trained Kimi-K3 layer0."""
from pathlib import Path
import datetime, hashlib, json, statistics, sys, time
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
SYS=ROOT/"research/kda_system"
sys.path.insert(0,str(SYS))
from balanced_affinity import configure,verify
cpus=configure(64)
import torch
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
affinity=verify(64,cpus)
from complete_layer_impl import DenseLayer,weights,error,H,D
torch.ops.load_library(str(ROOT/".cache/torch_extensions/kda_gpu_port_v5_20261111/kda_gpu_port_v5.so"))
torch.ops.load_library(str(ROOT/".cache/torch_extensions/kda_system/kda_system.so"))
oracle=ROOT/".cache/kda_trained/layer_oracles/large_observation.pt"
data=torch.load(oracle,weights_only=True)
layer=DenseLayer(weights())
cu=data["cu"].to(torch.int32).contiguous()
idx=data["indices"].to(torch.int32).contiguous()
(q,k,v,g,beta,_),_=layer.prepare(data["hidden"],cu,None)
assert q.shape==(1024,H,D) and g.shape==(1024,H,D)
names=("q_norm","k_norm","gate_prefix","diagonal","inter_inverse","recompute","state_update","readout")
def call():
    state=data["initial_state"].clone()
    t0=time.perf_counter_ns()
    out,_,phase=torch.ops.kda_gpu_port_v5.forward(
        q,k,v,g,beta,state,idx,cu,64,True,True,True)
    wall=(time.perf_counter_ns()-t0)/1e6
    values=[float(x)*1000 for x in phase.tolist()]
    assert len(values)==8
    return out,state,dict(zip(names,values)),wall
for _ in range(2): call()
rows=[]
for i in range(7):
    out,state,phase,wall=call()
    rows.append(dict(wall_ms=wall,**{k+"_ms":v for k,v in phase.items()},
                     unassigned_ms=wall-sum(phase.values())))
ref_state=data["initial_state"].clone()
ref,_=torch.ops.kda_system.forward(q,k,v,g,beta,ref_state,idx,cu,32,7)
output_error=error(out,ref)
state_error=error(state,ref_state)
assert output_error["normalized_rms"]<.02,output_error
assert state_error["normalized_rms"]<.02,state_error
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
receipt=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    model="moonshotai/Kimi-K3",revision="f831ab66814297da540d832a5235f8e904f29d06",
    layer=0,phase="prefill",tokens=1024,heads=H,head_dim=D,cores=64,affinity=affinity,
    source_sha256=sha(SYS/"gpu_naive_port_v5_20261111/kda_gpu_port_v5.cpp"),
    binary_sha256=sha(ROOT/".cache/torch_extensions/kda_gpu_port_v5_20261111/kda_gpu_port_v5.so"),
    script_sha256=sha(__file__),oracle_sha256=sha(oracle),
    output_error=output_error,state_error=state_error,
    windows=rows,medians_ms={key:statistics.median(row[key] for row in rows) for key in rows[0]},
    scope="Frozen GPU-flow port phases for trained K3 layer0; a separate core-only instrumented diagnostic, not the same full-layer windows.")
dest=ROOT/"reports/kda_system/gpu_graph_cpu_baseline_20261128"/(
    "k3_core_phase_profile_"+datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")+".json")
assert not dest.exists()
dest.write_text(json.dumps(receipt,indent=2)+"\n")
print("GPU_FLOW_K3_CORE_PHASE_PROFILE_COMPLETE",str(dest),json.dumps(receipt["medians_ms"]),flush=True)
