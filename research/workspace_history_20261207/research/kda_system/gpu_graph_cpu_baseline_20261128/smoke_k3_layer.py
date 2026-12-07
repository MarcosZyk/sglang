"""One trained Kimi-K3 dense KDA layer prefill correctness smoke in Docker."""
from pathlib import Path
import datetime, hashlib, json, sys
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
SYS=ROOT/"research/kda_system"
sys.path.insert(0,str(SYS))
from balanced_affinity import configure,verify
cpus=configure(64)
import torch
import torch.nn.functional as F
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
affinity=verify(64,cpus)
from complete_layer_impl import DenseLayer,weights,error,H,D,EPS
for rel in (
    ".cache/torch_extensions/kda_short_conv_20261127/kda_short_conv_20261127.so",
    ".cache/torch_extensions/kda_short_conv_fused_v2_20261128/kda_short_conv_fused_v2_20261128.so",
    ".cache/torch_extensions/kda_gpu_port_v5_20261111/kda_gpu_port_v5.so",
    ".cache/torch_extensions/kda_gpu_graph_baseline_20261128/kda_gpu_graph_baseline_20261128.so",
    ".cache/torch_extensions/kda_system/kda_system.so",
):
    torch.ops.load_library(str(ROOT/rel))
oracle=ROOT/".cache/kda_trained/layer_oracles/large_observation.pt"
data=torch.load(oracle,weights_only=True)
assert int(data["cu"][-1])==1024 and len(data["indices"])==1
layer=DenseLayer(weights())
w=layer.w
hidden=data["hidden"]
x=layer.norm(hidden,"input_layernorm")
mixed=torch.cat([F.linear(x,w[f"self_attn.{key}_proj.weight"]) for key in ("q","k","v")],dim=-1).contiguous()
raw_gate=F.linear(F.linear(x,w["self_attn.f_a_proj.weight"]),w["self_attn.f_b_proj.weight"]).contiguous()
raw_beta=F.linear(x,w["self_attn.b_proj.weight"]).contiguous()
norm_gate=F.linear(x,w["self_attn.g_proj.weight"]).contiguous()
conv_weight=torch.cat([w[f"self_attn.{key}_conv1d.weight"].float().reshape(H*D,-1) for key in ("q","k","v")],dim=0).contiguous()
conv_state=torch.zeros(1,3*H*D,3,dtype=torch.float32)
core_state=data["initial_state"].clone()
prefix=torch.zeros(1,dtype=torch.int32)
idx=data["indices"].to(torch.int32).contiguous()
cu=data["cu"].to(torch.int32).contiguous()
workspace=torch.ops.kda_gpu_graph_baseline.reserve_forward_workspace(mixed,1024,H)
out,phases=torch.ops.kda_gpu_graph_baseline.forward(
    mixed,raw_gate,raw_beta,norm_gate,conv_weight,None,
    w["self_attn.A_log"],w["self_attn.dt_bias"],w["self_attn.o_norm.weight"],None,
    conv_state,core_state,idx,cu,prefix,-5.0,float(EPS),False,True)
assert out.shape==(1024,H*D) and phases.numel()==5
# Independent trained-layer oracle uses the validated token recurrence.
(q,k,v,g,beta,gate),_=layer.prepare(hidden,cu,None)
reference_state=data["initial_state"].clone()
ref_core,_=torch.ops.kda_system.forward(q,k,v,g,beta,reference_state,idx,cu,32,7)
reference=(ref_core.float()*torch.rsqrt(ref_core.float().square().mean(-1,keepdim=True)+EPS)
           *w["self_attn.o_norm.weight"].float()*gate.float().sigmoid()).to(torch.bfloat16).reshape(1024,H*D)
output_error=error(out,reference)
state_error=error(core_state,reference_state)
assert output_error["normalized_rms"]<.02,output_error
assert state_error["normalized_rms"]<.02,state_error
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
receipt=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    model="moonshotai/Kimi-K3",revision="f831ab66814297da540d832a5235f8e904f29d06",
    layer=0,tokens=1024,heads=H,head_dim=D,affinity=affinity,
    output_error=output_error,state_error=state_error,
    workspace_bytes=workspace,phase_ms=[float(x) for x in phases.tolist()],
    oracle_sha256=sha(oracle),script_sha256=sha(__file__),
    wrapper_binary_sha256=sha(ROOT/".cache/torch_extensions/kda_gpu_graph_baseline_20261128/kda_gpu_graph_baseline_20261128.so"),
    port_binary_sha256=sha(ROOT/".cache/torch_extensions/kda_gpu_port_v5_20261111/kda_gpu_port_v5.so"))
dest=ROOT/"reports/kda_system/gpu_graph_cpu_baseline_20261128/k3_layer_smoke.json"
assert not dest.exists()
dest.write_text(json.dumps(receipt,indent=2)+"\n")
print("GPU_GRAPH_CPU_BASELINE_K3_SMOKE_COMPLETE",json.dumps(
    {"output_error":output_error,"state_error":state_error}),flush=True)
