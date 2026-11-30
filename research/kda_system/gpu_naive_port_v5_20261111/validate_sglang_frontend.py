"""Call SGLang's actual CPU extend/decode methods with the shared adapter."""
from pathlib import Path
import datetime,hashlib,importlib.metadata,json,os
assert Path("/.dockerenv").exists()
R=Path("/workspace");S=R/"research/kda_system/gpu_naive_port_v5_20261111";O=R/"reports/kda_system/gpu_naive_port_v5_20261111"
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_grad_enabled(False);torch.manual_seed(20261111)
import sglang_runtime_v2 as runtime
from sglang.srt.layers.attention.linear.kernels import kda_triton
from sglang.srt.layers.attention.linear.kernels import kernel_backend
original_extend=kda_triton.TritonKDAKernel.extend
kernel=runtime.install()
assert kernel.extend.__func__ is original_extend
assert not kernel.supports_packed_decode and not kernel.supports_track_state_snapshot
checks=[];record=dict(complete=False,checks=checks,scope="Untimed real SGLang kernel-front-end API/numerical validation; no full-model latency claim")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save():(O/"SGLANG_FRONTEND_VALIDATION.json").write_text(json.dumps(record,indent=2)+"\n")
def error(a,b):
 delta=a.float()-b.float();return float(delta.square().mean().sqrt()/b.float().square().mean().sqrt().clamp_min(1e-12))
save()
for phase,lengths in [("prefill",[17,65]),("prefill",[1]),("decode",[1,1])]:
 T=sum(lengths);H=2;B=len(lengths)
 q=torch.randn(1,T,H,128,dtype=torch.bfloat16);k=torch.randn_like(q);v=torch.randn_like(q)*.1
 raw=torch.randn_like(q);beta=torch.randn(1,T,H,dtype=torch.bfloat16)
 A_log=torch.randn(H)*.01;bias=torch.randn(H*128)*.1
 idx=torch.arange(B,dtype=torch.int32);cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32)
 for bound in [None,-5.]:
  initial=torch.randn(B+2,H,128,128)*.01
  for chosen in ["gpu_naive","amx_C64","amx_C32"]:
   runtime.IMPLEMENTATION=chosen;state=initial.clone();control=initial.clone()
   snapshots=[x.clone() for x in [q,k,v,raw,beta,A_log,bias,idx,cu]]
   expected=runtime.execute(q,k,v,raw,beta,states=control,indices=idx,cu=cu,A_log=A_log,dt_bias=bias,lower_bound=bound,beta_is_raw=True,phase=phase,implementation=chosen)
   if phase=="prefill":
    result=kernel.extend(q,k,v,raw,beta,ssm_states=state,cache_indices=idx,query_start_loc=cu,A_log=A_log,dt_bias=bias,lower_bound=bound,beta_is_raw=True)
    assert isinstance(result,tuple) and len(result)==2
    got,intermediate=result;assert intermediate is None
   else:
    got=kernel.decode(q,k,v,raw,beta,A_log=A_log,dt_bias=bias,ssm_states=state,cache_indices=idx,query_start_loc=cu,lower_bound=bound)
    assert isinstance(got,torch.Tensor)
   assert torch.equal(got,expected) and torch.equal(state,control) and got.shape==q.shape
   for value,snapshot in zip([q,k,v,raw,beta,A_log,bias,idx,cu],snapshots):assert torch.equal(value,snapshot)
   checks.append(dict(kind="real_SGLang_"+("extend" if phase=="prefill" else "decode"),lengths=lengths,implementation=chosen,bound=bound,output_state_bitwise_with_core=True,return_contract="(Tensor, None)" if phase=="prefill" else "Tensor"));save()
# A trained H32 ragged call through the original SGLang extend implementation.
trace_path=R/"reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt";trace=torch.load(trace_path,weights_only=True)
lengths=[326,624,1286,2908];T=sum(lengths);B=len(lengths);ix=torch.arange(T)%trace["q"].shape[0]
q,k,v,g,beta=[trace[key][ix].contiguous().unsqueeze(0) for key in ["q","k","v","g","beta"]]
H=q.shape[2];initial=torch.randn(B+2,H,128,128)*.01
idx=torch.arange(B,dtype=torch.int32);cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32)
control=initial.clone();runtime.IMPLEMENTATION="gpu_naive"
reference,_=kernel.extend(q,k,v,g,beta,ssm_states=control,cache_indices=idx,query_start_loc=cu,beta_is_raw=False)
for chosen in ["gpu_naive","amx_C64","amx_C32"]:
 runtime.IMPLEMENTATION=chosen;state=initial.clone()
 got,intermediate=kernel.extend(q,k,v,g,beta,ssm_states=state,cache_indices=idx,query_start_loc=cu,beta_is_raw=False)
 oe,se=error(got,reference),error(state,control)
 assert oe<.03 and se<.03 and intermediate is None and bool(got.isfinite().all()) and bool(state.isfinite().all())
 checks.append(dict(kind="trained_H32_real_SGLang_extend",lengths=lengths,implementation=chosen,output_normalized_rms=oe,state_normalized_rms=se));save()
# Snapshot options fail before changing serving state.
state=initial.clone()
try:kernel.extend(q,k,v,g,beta,ssm_states=state,cache_indices=idx,query_start_loc=cu,return_intermediate_states=True)
except NotImplementedError:pass
else:raise AssertionError("Unsupported snapshots accepted")
assert torch.equal(state,initial);checks.append(dict(kind="real_extend_unsupported_snapshot_rejected"))
record.update(complete=True,check_count=len(checks),finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),sglang_cpu_version=importlib.metadata.version("sglang-cpu"),frozen_numerical_core_sha256=sha(R/".cache/torch_extensions/kda_gpu_port_v5_20261111/kda_gpu_port_v5.so"),frozen_operator_plan_sha256=sha(O/"benchmark/plan.json"),hashes={(str(p.relative_to(R)) if p.is_relative_to(R) else str(p)):sha(p) for p in [S/"sglang_runtime_v2.py",Path(__file__),Path(kda_triton.__file__),trace_path]},patch_scope="The test process only; existing servers unchanged")
save();print("REAL SGLANG FRONTEND CHECKS PASSED",len(checks),flush=True)
