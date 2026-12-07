"""Exercise the selected cache core through SGLang's actual extend/decode API."""
from common_v3 import *
torch,trace,receipt,cpus=setup_v3(32)
sys.path.insert(0,str(S.parent))
from sglang.srt.layers.attention.linear.kernels import kda_triton
before_import=getattr(kda_triton,"chunk_kda",None);old_extend=kda_triton.TritonKDAKernel.extend
from cache_tuning_20261111 import sglang_adapter_cache as runtime
assert getattr(kda_triton,"chunk_kda",None) is before_import,"Import must not install a server patch"
kernel=runtime.install();assert kernel.extend.__func__ is old_extend
assert not kernel.supports_track_state_snapshot and not kernel.supports_packed_decode
out=O/"SELECTED_RUNTIME_VALIDATION.json";assert not out.exists()
checks=[];record=dict(complete=False,environment=receipt,checks=checks,scope="Untimed real SGLang extend/decode validation for selected C32 numerical binary; test process only")
write(out,record)
def invoke(phase,q,k,v,g,beta,state,idx,cu,params):
 if phase=="prefill":
  result=kernel.extend(q,k,v,g,beta,ssm_states=state,cache_indices=idx,query_start_loc=cu,**params)
  assert isinstance(result,tuple) and len(result)==2 and result[1] is None
  return result[0]
 return kernel.decode(q,k,v,g,beta,ssm_states=state,cache_indices=idx,query_start_loc=cu,**params)
torch.manual_seed(2026111137)
for phase,lengths in [("prefill",[17,65]),("prefill",[1]),("decode",[1,1])]:
 T=sum(lengths);H=2;B=len(lengths)
 q=torch.randn(1,T,H,128,dtype=torch.bfloat16);k=torch.randn_like(q);v=torch.randn_like(q)*.1
 raw=torch.randn_like(q);beta=torch.randn(1,T,H,dtype=torch.bfloat16)
 A_log=torch.randn(H)*.01;bias=torch.randn(H*128)*.1
 idx=torch.arange(B,dtype=torch.int32);cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32)
 for bound in [None,-5.]:
  initial=torch.randn(B+2,H,128,128)*.01;state=initial.clone();control=initial.clone();base=initial.clone()
  snapshots=[x.clone() for x in [q,k,v,raw,beta,A_log,bias,idx,cu]]
  gate,b=runtime.shared.prepare(raw,beta,T,H,A_log=A_log,dt_bias=bias,lower_bound=bound,beta_is_raw=True)
  op=torch.ops.kda_cache.reference
  expected,_=op(q[0],k[0],v[0],gate,b,control,idx,cu,32,7 if phase=="prefill" else 2,447)
  old,_=torch.ops.kda_flow.reference(q[0],k[0],v[0],gate,b,base,idx,cu,32,7 if phase=="prefill" else 2,31)
  assert torch.equal(expected,old) and torch.equal(control,base)
  got=invoke(phase,q,k,v,raw,beta,state,idx,cu,dict(A_log=A_log,dt_bias=bias,lower_bound=bound,beta_is_raw=True) if phase=="prefill" else dict(A_log=A_log,dt_bias=bias,lower_bound=bound))
  assert torch.equal(got,expected.unsqueeze(0)) and torch.equal(state,control) and got.shape==q.shape
  for value,snapshot in zip([q,k,v,raw,beta,A_log,bias,idx,cu],snapshots):assert torch.equal(value,snapshot)
  checks.append(dict(kind="real_SGLang_"+phase,lengths=lengths,bound=bound,output_and_state_bitwise_with_selected_core_and_existing_same_chunk_path=True));write(out,record)
# Real H32 ragged frontend compares all output and state to the frozen GPU port.
w=workload(torch,trace,[326,624,1286,2908],seed=37,nonzero=True)
q,k,v,g,beta=[x.unsqueeze(0) for x in w["tensors"]]
reference_state=w["initial"].clone()
ref,_=torch.ops.kda_gpu_port_v5.core(*w["tensors"],reference_state,w["idx"],w["cu"],64,True,True)
got,intermediate=kernel.extend(q,k,v,g,beta,ssm_states=w["state"],cache_indices=w["idx"],query_start_loc=w["cu"],beta_is_raw=False)
oe,se=error(torch,got[0],ref),error(torch,w["state"],reference_state)
assert oe["finite"] and se["finite"] and oe["normalized_rms"]<.02 and se["normalized_rms"]<.02 and intermediate is None
assert torch.equal(w["state"][-2:],w["initial"][-2:])
checks.append(dict(kind="trained_H32_ragged_actual_SGLang_extend",lengths=w["lengths"],output_error=oe,state_error=se));write(out,record)
# Rejection must happen before any persistent state is changed.
for kind,kwargs in [("unsupported_snapshot",dict(return_intermediate_states=True)),("duplicate_live_slots",dict())]:
 state=w["initial"].clone();idx=w["idx"].clone()
 if kind=="duplicate_live_slots":idx[1]=idx[0]
 try:kernel.extend(q,k,v,g,beta,ssm_states=state,cache_indices=idx,query_start_loc=w["cu"],beta_is_raw=False,**kwargs)
 except (RuntimeError,NotImplementedError):pass
 else:raise AssertionError(kind+" unexpectedly accepted")
 assert torch.equal(state,w["initial"]);checks.append(dict(kind=kind,rejected_before_state_change=True));write(out,record)
state=w["initial"].clone()
try:runtime.selected_runtime.forward(*w["tensors"],state,w["idx"],w["cu"],phase="decode")
except NotImplementedError:pass
else:raise AssertionError("Multi-token decode accepted")
assert torch.equal(state,w["initial"]);checks.append(dict(kind="multi_token_decode_rejected_before_state_change"))
from balanced_affinity import verify
record.update(complete=True,check_count=len(checks),last_affinity=verify(32,cpus),finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 hashes={str(f.relative_to(R)):sha(f) for f in [Path(__file__),S/"selected_runtime.py",S/"sglang_adapter_cache.py",S.parent/"gpu_naive_port_v5_20261111/sglang_runtime_v2.py",R/".cache/torch_extensions/kda_cache_20261111/kda_cache.so"]},
 policy="C32/variant13, mode7 for extend (existing <=16-token SIMD fallback), mode2 for one-token decode; no live server mutated")
write(out,record);print("SELECTED REAL SGLANG FRONTEND VALIDATED",len(checks),"trained normalized errors",oe["normalized_rms"],se["normalized_rms"],flush=True)
