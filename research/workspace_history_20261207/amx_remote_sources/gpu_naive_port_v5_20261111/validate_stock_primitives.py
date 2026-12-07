"""CPU primitive portability: strided BF16 dots, AVX-512 path and trained recurrence."""
from pathlib import Path
import datetime,hashlib,json,os
assert Path("/.dockerenv").exists()
R=Path("/workspace");S=R/"research/kda_system/gpu_naive_port_v5_20261111";O=R/"reports/kda_system/gpu_naive_port_v5_20261111"
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_grad_enabled(False);torch.manual_seed(20261111)
old_library=R/".cache/torch_extensions/kda_gpu_port_v3_20261111/kda_gpu_port_v3.so"
new_library=R/".cache/torch_extensions/kda_gpu_port_v5_20261111/kda_gpu_port_v5.so"
assert hashlib.sha256(old_library.read_bytes()).hexdigest()=="a0da009ee49d7bff373dc93b6dd540f5a02fc9adcb3e447783ac8a93118ec4f0"
torch.ops.load_library(str(old_library));torch.ops.load_library(str(new_library))
assert torch.ops.kda_gpu_port_v5.primitive_vector_widths()==[16,32]
checks=[];result=dict(complete=False,checks=checks,source_sha256=hashlib.sha256((S/"kda_gpu_port_v5.cpp").read_bytes()).hexdigest(),v3_binary_sha256=hashlib.sha256(old_library.read_bytes()).hexdigest(),v5_binary_sha256=hashlib.sha256(new_library.read_bytes()).hexdigest(),scope="Portability/fairness repair only; no AMX redesign imported")
def save():(O/"STOCK_PRIMITIVES_VALIDATION.json").write_text(json.dumps(result,indent=2)+"\n")
save()
for M,N,K in [(16,16,128),(64,32,128),(64,64,128),(64,128,64),(32,128,64)]:
 aa=torch.randn(M,K+16,dtype=torch.bfloat16);bb=torch.randn(K,N+16,dtype=torch.bfloat16)
 a=aa[:,8:8+K];b=bb[:,8:8+N];initial=torch.randn(M,N)*.01
 expected=a.float()@b.float()
 for add in [False,True]:
  got=torch.ops.kda_gpu_port_v5.dense_bf_test(a,b,initial,add)
  target=expected+initial if add else expected
  nrms=float((got-target).square().mean().sqrt()/target.square().mean().sqrt().clamp_min(1e-12))
  assert nrms<1e-6 and bool(got.isfinite().all()),(M,N,K,add,nrms)
  checks.append(dict(kind="generic_strided_BF16_dot",M=M,N=N,K=K,lda=a.stride(0),ldb=b.stride(0),column_offset=8,add=add,normalized_rms=nrms));save()
trace_path=R/"reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
trace=torch.load(trace_path,weights_only=True)
cases=[([1],2,False),([1],2,True),([1,1,1,1],32,False),([17],2,True),([63],2,True),([64],2,True),([65],2,True),([326],32,True),([1286],32,True),([0,17,65],2,True),([326,624,1286,2908],32,True),([6843],32,True)]
for lengths,H,force in cases:
 T=sum(lengths);ix=torch.arange(T)%trace["q"].shape[0]
 q,k,v,g,beta=[trace[key][ix,:H].contiguous() for key in ["q","k","v","g","beta"]]
 # Noncompact input rows are a supported common interface, not layout tuning.
 if T==65:
  backing=torch.empty(T,H*2,128,dtype=torch.bfloat16);backing[:,::2]=q;q=backing[:,::2]
 B=len(lengths);idx=torch.arange(B,dtype=torch.int32);cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32)
 if lengths==[0,17,65]:idx=torch.tensor([2,-1,1],dtype=torch.int32)
 initial=torch.randn(B+3,H,128,128)*.01;p2=initial.clone();p3=initial.clone()
 for continuation in range(2):
  o2,s2=torch.ops.kda_gpu_port_v3.core(q,k,v,g,beta,p2,idx,cu,64,True,force)
  o3,s3=torch.ops.kda_gpu_port_v5.core(q,k,v,g,beta,p3,idx,cu,64,True,force)
  oe=float((o2.float()-o3.float()).square().mean().sqrt()/o2.float().square().mean().sqrt().clamp_min(1e-12))
  se=float((p2-p3).square().mean().sqrt()/p2.square().mean().sqrt().clamp_min(1e-12))
  assert oe<.005 and se<.005 and bool(o3.isfinite().all()) and bool(p3.isfinite().all()),(lengths,H,force,continuation,oe,se)
  assert s2.data_ptr()==p2.data_ptr() and s3.data_ptr()==p3.data_ptr()
  checks.append(dict(kind="trained_V3_standard_CPU_math_agreement",lengths=lengths,H=H,force_prefill=force,continuation=continuation,output_normalized_rms=oe,state_normalized_rms=se,output_bitwise=torch.equal(o2,o3),state_bitwise=torch.equal(p2,p3)));save()
result.update(complete=True,check_count=len(checks),trace_sha256=hashlib.sha256(trace_path.read_bytes()).hexdigest(),finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),affinity=sorted(os.sched_getaffinity(0)))
save();print("STOCK PRIMITIVES VALIDATION PASSED",len(checks),flush=True)
