"""Independent numerical preflight for the staged GPU port; no performance claims."""
from pathlib import Path
import concurrent.futures,datetime,hashlib,json,os
assert Path("/.dockerenv").exists()
R=Path("/workspace");S=R/"research/kda_system/gpu_naive_port_v3_20261111";O=R/"reports/kda_system/gpu_naive_port_v3_20261111"
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
torch.ops.load_library(str(R/".cache/torch_extensions/kda_gpu_port_v3_20261111/kda_gpu_port_v3.so"))
torch.ops.load_library(str(R/".cache/torch_extensions/kda_flow/kda_flow.so"))
SEED=20261111;torch.manual_seed(SEED)
def error(a,b):
 d=a.double()-b.double();y=b.double()
 return dict(finite=bool(a.isfinite().all()),max_abs=float(d.abs().max()) if d.numel() else 0.,
             normalized_rms=float(d.square().mean().sqrt()/y.square().mean().sqrt().clamp_min(1e-12)) if d.numel() else 0.)
def oracle(q,k,v,g,beta,initial,idx,cu):
 """FP64 token recurrence, independent of chunking/inverses/packing."""
 q=q.double();k=k.double();v=v.double();g=g.double();beta=beta.double()
 q=q/(q.square().sum(-1,keepdim=True)+1e-6).sqrt()/(q.shape[-1]**.5)
 k=k/(k.square().sum(-1,keepdim=True)+1e-6).sqrt()
 state=initial.double().clone();out=torch.zeros_like(v)
 for n,slot in enumerate(idx.tolist()):
  if slot<0:continue
  z=state[slot]
  for t in range(int(cu[n]),int(cu[n+1])):
   z.mul_(g[t].exp()[:,None,:])
   prediction=torch.bmm(z,k[t].unsqueeze(-1)).squeeze(-1)
   delta=beta[t,:,None]*(v[t]-prediction)
   z.add_(delta[:,:,None]*k[t,:,None,:])
   out[t]=torch.bmm(z,q[t].unsqueeze(-1)).squeeze(-1)
 return out,state
checks=[]
record=dict(complete=False,seed=SEED,checks=checks,scope="One-core numerical validation; no kernel latency results",
            source_sha256=hashlib.sha256((S/"kda_gpu_port_v3.cpp").read_bytes()).hexdigest(),
            binary_sha256=hashlib.sha256((R/".cache/torch_extensions/kda_gpu_port_v3_20261111/kda_gpu_port_v3.so").read_bytes()).hexdigest())
name="validation_"+record["source_sha256"][:12]+".json"
def save(): (O/name).write_text(json.dumps(record,indent=2)+"\n")
save()
for M,N,K in [(16,16,128),(64,128,64),(64,32,128),(32,128,64)]:
 a=torch.randn(M,K);b=torch.randn(K,N);expected=a.bfloat16().float()@b.bfloat16().float()
 got=torch.ops.kda_gpu_port_v3.dense_test(a,b);e=error(got,expected)
 assert e["finite"] and e["normalized_rms"]<1e-6,(M,N,K,e)
 checks.append(dict(kind="generic_library_dot",M=M,N=N,K=K,error=e));save()
for lengths in [[1],[2],[17],[63],[64],[65],[129],[0,17,65],[0,0]]:
 T=sum(lengths);H=2;N=len(lengths);idx=torch.arange(N,dtype=torch.int32)
 cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32)
 q=torch.randn(T,H,128,dtype=torch.bfloat16);k=torch.randn_like(q);v=torch.randn_like(q)*.1
 g=-torch.rand(T,H,128)*5;g[:,:,::17]=-1e-5;beta=torch.rand(T,H)
 initial=torch.randn(N+3,H,128,128)*.01
 eo,es=oracle(q,k,v,g,beta,initial,idx,cu)
 for force in ([False,True] if T<=2 else [False]):
  pool=initial.clone();got,ret,_=torch.ops.kda_gpu_port_v3.forward(q,k,v,g,beta,pool,idx,cu,64,True,False,force)
  oe,se=error(got,eo),error(pool,es)
  assert oe["finite"] and se["finite"] and oe["normalized_rms"]<.02 and se["normalized_rms"]<.02,(lengths,force,oe,se)
  assert ret.data_ptr()==pool.data_ptr()
  checks.append(dict(kind="fp64_recurrence",lengths=lengths,force_prefill=force,output=oe,state=se));save()
# Noncompact QKV, invalid slot, unused pool rows, continuing state and output ownership.
lengths=[0,17,65];T=sum(lengths);H=2;idx=torch.tensor([2,-1,1],dtype=torch.int32);cu=torch.tensor([0,0,17,T],dtype=torch.int32)
q=torch.randn(T,H*2,128,dtype=torch.bfloat16)[:,::2];k=torch.randn_like(q);v=torch.randn_like(q)*.1
g=-torch.rand(T,H,128)*2;beta=torch.rand(T,H);initial=torch.randn(5,H,128,128)*.01
snapshots=[z.clone() for z in [q,k,v,g,beta,idx,cu]]
pool=initial.clone();es=initial.double().clone();old=None;old_copy=None
for step in range(3):
 eo,es=oracle(q,k,v,g,beta,es,idx,cu)
 got,_,_=torch.ops.kda_gpu_port_v3.forward(q,k,v,g,beta,pool,idx,cu,64,True,False,False)
 oe,se=error(got,eo),error(pool,es)
 assert oe["normalized_rms"]<.02 and se["normalized_rms"]<.02,(step,oe,se)
 assert torch.count_nonzero(got[:17])==0 and torch.equal(pool[[0,2,3,4]],initial[[0,2,3,4]])
 if old is not None:assert old.data_ptr()!=got.data_ptr() and torch.equal(old,old_copy)
 old,old_copy=got,got.clone()
 checks.append(dict(kind="continuation_ownership",step=step,output=oe,state=se));save()
for value,snapshot in zip([q,k,v,g,beta,idx,cu],snapshots):assert torch.equal(value,snapshot)
for bad_idx,bad_cu in [(torch.tensor([1,1,2],dtype=torch.int32),cu),(torch.tensor([5,-1,1],dtype=torch.int32),cu),(idx,torch.tensor([0,1,17,T+1],dtype=torch.int32))]:
 pool=initial.clone()
 try:torch.ops.kda_gpu_port_v3.forward(q,k,v,g,beta,pool,bad_idx,bad_cu,64,True,False,False)
 except RuntimeError:pass
 else:raise AssertionError("Malformed metadata accepted")
 assert torch.equal(pool,initial);checks.append(dict(kind="reject_before_state_write"));save()
# Captured trained A3B operands, not generated random token activations.
trace_path=R/"reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
trace=torch.load(trace_path,weights_only=True)
q,k,v,g,beta=[trace[key][:1286,:2].contiguous() for key in ["q","k","v","g","beta"]]
idx=torch.tensor([0],dtype=torch.int32);cu=torch.tensor([0,1286],dtype=torch.int32);initial=torch.zeros(3,2,128,128)
eo,es=oracle(q,k,v,g,beta,initial,idx,cu)
pool=initial.clone();got,_,_=torch.ops.kda_gpu_port_v3.forward(q,k,v,g,beta,pool,idx,cu,64,True,False,False)
oe,se=error(got,eo),error(pool,es)
assert oe["finite"] and se["finite"] and oe["normalized_rms"]<.02 and se["normalized_rms"]<.02,("trained",oe,se)
checks.append(dict(kind="trained_fp64_recurrence",T=1286,H=2,output=oe,state=se,trace_sha256=hashlib.sha256(trace_path.read_bytes()).hexdigest()));save()
# Full H32 continued requests compared at the existing serving-core boundary.
q,k,v,g,beta=[trace[key][:1286].contiguous() for key in ["q","k","v","g","beta"]]
initial=torch.zeros(3,32,128,128);new=initial.clone()
got,_,_=torch.ops.kda_gpu_port_v3.forward(q,k,v,g,beta,new,idx,cu,64,True,False,False)
for C in [64,32]:
 ref=initial.clone();ro,_=torch.ops.kda_flow.reference(q,k,v,g,beta,ref,idx,cu,C,7,31)
 oe,se=error(got,ro),error(new,ref)
 assert oe["finite"] and se["finite"] and oe["normalized_rms"]<.03 and se["normalized_rms"]<.03,("serving",C,oe,se)
 checks.append(dict(kind="trained_H32_existing_core",T=1286,chunk=C,output=oe,state=se));save()
# Timed two-output API has identical math and no stats allocation or clocks.
pool=initial.clone();co,cs=torch.ops.kda_gpu_port_v3.core(q,k,v,g,beta,pool,idx,cu,64,True,True)
assert torch.equal(co,got) and torch.equal(pool,new) and cs.data_ptr()==pool.data_ptr()
checks.append(dict(kind="uninstrumented_api_bitwise_equivalent"));save()
pool=initial.clone();po,_,stats=torch.ops.kda_gpu_port_v3.forward(q,k,v,g,beta,pool,idx,cu,64,True,True,True)
assert torch.equal(po,got) and torch.equal(pool,new) and stats.numel()==8 and bool((stats>=0).all())
checks.append(dict(kind="profile_math_unchanged_eight_phases"));save()
record.update(complete=True,finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),check_count=len(checks),affinity=sorted(os.sched_getaffinity(0)))
save();print("GPU PORT NUMERICAL CHECKS PASSED",len(checks),name,flush=True)
