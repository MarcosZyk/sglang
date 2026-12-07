"""Kimi-K3 layer0 prefill full latency breakdown for unified KDA v3."""
from pathlib import Path
import datetime, hashlib, json, os, statistics, sys, time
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
from complete_layer_impl import DenseLayer,weights,error,H,D,EPS,CONFIG
BASE=SYS/"gated_norm_prealloc_20261128"
sys.path.insert(0,str(BASE))
import unified_runtime_v3
unified_runtime_v3.load()
torch.ops.load_library(str(ROOT/".cache/torch_extensions/kda_unified_cpu_v2_20261128/kda_unified_cpu_v2_20261128.so"))
torch.ops.load_library(str(ROOT/".cache/torch_extensions/kda_system/kda_system.so"))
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
core_state=torch.zeros(1,H,D,D,dtype=torch.float32)
prefix=torch.zeros(1,dtype=torch.int32)
idx=data["indices"].to(torch.int32).contiguous()
cu=data["cu"].to(torch.int32).contiguous()
assert mixed.shape==(1024,3*H*D) and conv_weight.shape==(3*H*D,4)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
reserve_start=time.perf_counter_ns()
workspace_bytes=torch.ops.kda_unified_cpu_v3.reserve_norm_workspace(mixed,1024,H)
first_reserve_ms=(time.perf_counter_ns()-reserve_start)/1e6

def call_v2():
    conv_state.zero_()
    core_state.copy_(data["initial_state"])
    return torch.ops.kda_unified_cpu_v2.forward(
        mixed,raw_gate,raw_beta,norm_gate,conv_weight,None,
        w["self_attn.A_log"],w["self_attn.dt_bias"],w["self_attn.o_norm.weight"],None,
        conv_state,core_state,idx,cu,prefix,-5.0,float(EPS),False,1,True)

def call():
    conv_state.zero_()
    core_state.copy_(data["initial_state"])
    t0=time.perf_counter_ns()
    value,phase=torch.ops.kda_unified_cpu_v3.forward(
        mixed,raw_gate,raw_beta,norm_gate,conv_weight,None,
        w["self_attn.A_log"],w["self_attn.dt_bias"],w["self_attn.o_norm.weight"],None,
        conv_state,core_state,idx,cu,prefix,-5.0,float(EPS),False,1,True)
    return value,phase,(time.perf_counter_ns()-t0)/1e6
# Reference uses independent K3 layer prepare + validated CPU recurrence.
(q,k,v,g,beta,gate),_=layer.prepare(hidden,cu,None)
ref_pool=data["initial_state"].clone()
ref_core,_=torch.ops.kda_system.forward(q,k,v,g,beta,ref_pool,idx,cu,32,7)
reference=(ref_core.float()*torch.rsqrt(ref_core.float().square().mean(-1,keepdim=True)+EPS)
           *w["self_attn.o_norm.weight"].float()*gate.float().sigmoid()).to(torch.bfloat16).reshape(1024,H*D)
v2_result,_=call_v2()
v2_conv=conv_state.clone()
v2_core=core_state.clone()
v3_result,_,_=call()
bitwise_v2=dict(output=bool(torch.equal(v2_result,v3_result)),
                conv_state=bool(torch.equal(v2_conv,conv_state)),
                core_state=bool(torch.equal(v2_core,core_state)))
assert all(bitwise_v2.values()),bitwise_v2
for _ in range(2):call()
rows=[]
for _ in range(7):
    result,phase,wall=call()
    values=phase.tolist()
    rows.append(dict(operator_wall_ms=wall,prepare_ms=values[0],short_conv_ms=values[1],
                     gate_beta_ms=values[2],recurrence_ms=values[3],gated_norm_ms=values[4]))
check=error(result,reference)
state_check=error(core_state,ref_pool)
assert check["normalized_rms"]<.02,check
def full_layer():
    conv_state.zero_()
    core_state.copy_(data["initial_state"])
    t0=time.perf_counter_ns()
    x0=layer.norm(hidden,"input_layernorm")
    t_input_norm=time.perf_counter_ns()
    projected=torch.cat([F.linear(x0,w[f"self_attn.{key}_proj.weight"]) for key in ("q","k","v")],dim=-1).contiguous()
    t_qkv=time.perf_counter_ns()
    rg=F.linear(F.linear(x0,w["self_attn.f_a_proj.weight"]),w["self_attn.f_b_proj.weight"]).contiguous()
    rb=F.linear(x0,w["self_attn.b_proj.weight"]).contiguous()
    ng=F.linear(x0,w["self_attn.g_proj.weight"]).contiguous()
    t1=time.perf_counter_ns()
    z,phase=torch.ops.kda_unified_cpu_v3.forward(
        projected,rg,rb,ng,conv_weight,None,
        w["self_attn.A_log"],w["self_attn.dt_bias"],w["self_attn.o_norm.weight"],None,
        conv_state,core_state,idx,cu,prefix,-5.0,float(EPS),False,1,True)
    t2=time.perf_counter_ns()
    attn=F.linear(z,w["self_attn.o_proj.weight"])
    t3=time.perf_counter_ns()
    v=torch.stack([hidden,attn],dim=1).float()
    k=v*torch.rsqrt(v.square().mean(-1,keepdim=True)+EPS)
    scores=(k*(w["mlp_res_norm.weight"].float()*w["mlp_res_proj.weight"].squeeze(0).float())).sum(-1)
    mixed_hidden=torch.matmul(scores.softmax(-1).unsqueeze(1),v).squeeze(1).to(hidden.dtype)
    t_residual=time.perf_counter_ns()
    xx=layer.norm(mixed_hidden,"post_attention_layernorm")
    t_post_norm=time.perf_counter_ns()
    gu=torch.cat([F.linear(xx,w["mlp.gate_proj.weight"]),F.linear(xx,w["mlp.up_proj.weight"])],dim=-1)
    t_gate_up=time.perf_counter_ns()
    a,b=gu.chunk(2,dim=-1)
    a,b=a.float(),b.float()
    situ_beta=CONFIG["activation_situ_beta"]
    linear_beta=CONFIG["activation_situ_linear_beta"]
    a=situ_beta*torch.tanh(a/situ_beta)*a.sigmoid()
    b=linear_beta*torch.tanh(b/linear_beta)
    activated=(a*b).to(xx.dtype)
    t_activation=time.perf_counter_ns()
    mlp=F.linear(activated,w["mlp.down_proj.weight"])
    t_down=time.perf_counter_ns()
    output=attn+mlp
    t4=time.perf_counter_ns()
    phases=phase.tolist()
    return output,dict(
        input_norm_ms=(t_input_norm-t0)/1e6,
        input_qkv_projection_ms=(t_qkv-t_input_norm)/1e6,
        input_gate_projection_ms=(t1-t_qkv)/1e6,
        input_norm_and_projections_ms=(t1-t0)/1e6,
        unified_operator_ms=(t2-t1)/1e6,
        operator_prepare_ms=phases[0],
        short_conv_ms=phases[1],
        gate_beta_ms=phases[2],
        recurrence_ms=phases[3],
        gated_norm_ms=phases[4],
        operator_other_ms=(t2-t1)/1e6-sum(phases),
        output_projection_ms=(t3-t2)/1e6,
        residual_mix_ms=(t_residual-t3)/1e6,
        post_attention_norm_ms=(t_post_norm-t_residual)/1e6,
        mlp_gate_up_projection_ms=(t_gate_up-t_post_norm)/1e6,
        mlp_activation_ms=(t_activation-t_gate_up)/1e6,
        mlp_down_projection_ms=(t_down-t_activation)/1e6,
        final_add_ms=(t4-t_down)/1e6,
        residual_mlp_ms=(t4-t3)/1e6,
        whole_layer_ms=(t4-t0)/1e6)
for _ in range(2):full_layer()
full_rows=[]
for _ in range(5):
    full_output,timing=full_layer()
    full_rows.append(timing)
full_error=error(full_output,data["output"])
assert full_error["normalized_rms"]<.02,full_error
dest=ROOT/"reports/kda_system/gated_norm_prealloc_20261128/layer_breakdown_v3/k3_layer.json"
dest.parent.mkdir(parents=True,exist_ok=True)
assert not dest.exists()
rec=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    model="moonshotai/Kimi-K3",revision="f831ab66814297da540d832a5235f8e904f29d06",
    layer=0,phase="prefill",tokens=1024,heads=H,head_dim=D,cores=64,affinity=affinity,
    oracle_sha256=sha(oracle),script_sha256=sha(__file__),
    unified_source_sha256=sha(BASE/"kda_unified_v3.cpp"),
    unified_binary_sha256=sha(ROOT/".cache/torch_extensions/kda_unified_cpu_v3_20261128/kda_unified_cpu_v3_20261128.so"),
    output_error=check,state_error=state_check,full_layer_output_error=full_error,
    v2_bitwise=bitwise_v2,workspace_bytes=workspace_bytes,first_reserve_ms=first_reserve_ms,
    windows=rows,medians_ms={key:statistics.median(row[key] for row in rows) for key in rows[0]},
    full_layer_windows=full_rows,
    full_layer_medians_ms={key:statistics.median(row[key] for row in full_rows) for key in full_rows[0]},
    scope="Trained K3 layer0, preallocated-norm unified-v3 C++ operator, optimized recurrence, one 1024-token prefill. Full dense layer includes input projections, unified operator, output projection, residual and MLP. No decode.")
dest.write_text(json.dumps(rec,indent=2)+"\n")
print("K3_UNIFIED_V3_PREFILL",rec["medians_ms"],"full_layer",rec["full_layer_medians_ms"],"check",full_error,flush=True)
