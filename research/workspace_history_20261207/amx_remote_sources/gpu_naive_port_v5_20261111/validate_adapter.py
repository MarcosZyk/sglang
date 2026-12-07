"""Numerical/API check of the shared SGLang adapter; no server or timing."""
from pathlib import Path
import datetime,hashlib,json,os,torch
assert Path("/.dockerenv").exists()
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_grad_enabled(False);torch.manual_seed(20261111)
import sglang_runtime as runtime
R=Path("/workspace");S=R/"research/kda_system/gpu_naive_port_v5_20261111";O=R/"reports/kda_system/gpu_naive_port_v5_20261111"
checks=[]
for phase,lengths in [("prefill",[17,65]),("prefill",[1]),("decode",[1,1])]:
 T=sum(lengths);H=2;B=len(lengths)
 q=torch.randn(1,T,H,128,dtype=torch.bfloat16);k=torch.randn_like(q);v=torch.randn_like(q)*.1
 raw=torch.randn_like(q);beta=torch.randn(1,T,H,dtype=torch.bfloat16)
 A_log=torch.randn(H)*.01;bias=torch.randn(H*128)*.1
 idx=torch.arange(B,dtype=torch.int32);cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32)
 for bound in [None,-5.]:
  initial=torch.randn(B+2,H,128,128)*.01;reference=None;ref_state=None
  for chosen in ["gpu_naive","amx_C64","amx_C32"]:
   pool=initial.clone();snapshots=[x.clone() for x in [q,k,v,raw,beta,A_log,bias,idx,cu]]
   got=runtime.execute(q,k,v,raw,beta,states=pool,indices=idx,cu=cu,A_log=A_log,dt_bias=bias,lower_bound=bound,beta_is_raw=True,phase=phase,implementation=chosen)
   for value,snapshot in zip([q,k,v,raw,beta,A_log,bias,idx,cu],snapshots):assert torch.equal(value,snapshot)
   if reference is None:reference=got.clone();ref_state=pool.clone()
   oe=float((got.float()-reference.float()).square().mean().sqrt()/reference.float().square().mean().sqrt().clamp_min(1e-12))
   se=float((pool-ref_state).square().mean().sqrt()/ref_state.square().mean().sqrt().clamp_min(1e-12))
   assert oe<.03 and se<.03 and bool(got.isfinite().all()) and bool(pool.isfinite().all()),(phase,chosen,bound,oe,se)
   checks.append(dict(phase=phase,lengths=lengths,gate_branch="softplus" if bound is None else "bounded_sigmoid",implementation=chosen,output_normalized_rms=oe,state_normalized_rms=se,caller_inputs_unchanged=True))
kernel=runtime.install()
from sglang.srt.layers.attention.linear.kernels import kda_triton
assert kda_triton.chunk_kda is runtime.cpu_chunk_kda and kernel.decode.__func__ is runtime.cpu_decode
checks.append(dict(kind="process_local_SGLang_binding",default=runtime.IMPLEMENTATION,official_CPU_kernel=False))
pool=initial.clone()
try:runtime.execute(q,k,v,raw,beta,states=pool,indices=idx,cu=cu,phase="decode",unsupported_snapshot=True)
except NotImplementedError:pass
else:raise AssertionError("Unsupported option accepted")
assert torch.equal(pool,initial);checks.append(dict(kind="reject_unsupported_before_state_write"))
record=dict(complete=True,checks=checks,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope="Adapter numerical/API validation, not complete-model execution",hashes={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [S/"sglang_runtime.py",Path(__file__),R/".cache/torch_extensions/kda_gpu_port_v5_20261111/kda_gpu_port_v5.so"]})
(O/"ADAPTER_VALIDATION.json").write_text(json.dumps(record,indent=2)+"\n");print("SHARED ADAPTER CHECKS PASSED",len(checks),flush=True)
