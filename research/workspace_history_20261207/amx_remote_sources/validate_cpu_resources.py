"""Numerical and ownership validation for isolated resource variants; no timings."""
from pathlib import Path
import datetime, hashlib, json, os
assert Path('/.dockerenv').exists()
import torch
torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.set_grad_enabled(False)
R=Path('/workspace'); O=R/'reports/kda_system/cpu_resources_20261109'
for n in ['kda_optimality','kda_next','kda_cpu_resources']:
 torch.ops.load_library(str(R/'.cache/torch_extensions'/n/(n+'.so')))
torch.manual_seed(20261109); checks=[]
for lengths,H,strided in [([1],1,False),([2],1,False),([4],1,False),([8],1,False),([16],1,False),([0,1,4,16],3,True),([16,8,2],32,True),([1,1,1,1,1,1,1,1],32,True)]:
 T=sum(lengths); B=len(lengths)
 def inp():
  x=torch.randn(T,H*(2 if strided else 1),128,dtype=torch.bfloat16)
  return x[:,::2,:] if strided else x
 q,k,v=inp(),inp(),inp(); g=-torch.rand(T,H,128)*2; beta=torch.rand(T,H)
 initial=torch.randn(B+2,H,128,128)*.01; idx=torch.arange(B-1,-1,-1,dtype=torch.int32)
 if B>2: idx[1]=-1
 cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32)
 refpool=initial.clone(); ref=torch.ops.kda_optimality.forward(q,k,v,g,beta,refpool,idx,cu,32,7,7)[0]
 for rows in [16,32,64,128]:
  state=initial.clone(); out,returned=torch.ops.kda_cpu_resources.short(q,k,v,g,beta,state,idx,cu,rows)
  assert torch.equal(out,ref) and torch.equal(state,refpool)
  assert returned.data_ptr()==state.data_ptr()
  unused=set(range(B+2))-set(idx.tolist())
  assert all(torch.equal(state[s],initial[s]) for s in unused)
  checks.append(dict(kind='short',lengths=lengths,heads=H,strided=strided,rows=rows,bitwise_output_state=True,unused_slots_unchanged=True))
for T,H in [(1,32),(4,3),(1024,32),(1024,96)]:
 for dtype in [torch.float32,torch.bfloat16]:
  for bound in [0.,-5.]:
   for raw_beta in [False,True]:
    raw=torch.randn(T,H*2,128,dtype=dtype)[:,::2,:]*3
    beta=torch.randn(T,H*2,dtype=dtype)[:,::2]
    A=torch.linspace(-2,2,H); bias=torch.randn(H*128)
    a,b=torch.ops.kda_next.prepare(raw,beta,A,bias,bound,raw_beta)
    c,d=torch.ops.kda_cpu_resources.prepare(raw,beta,A,bias,bound,raw_beta)
    assert torch.equal(a,c) and torch.equal(b,d)
    checks.append(dict(kind='gate',tokens=T,heads=H,dtype=str(dtype),bound=bound,raw_beta=raw_beta,bitwise_to_original_fused=True))
# Reject invalid shared ownership and out-of-range recurrence lengths.
q=torch.randn(2,2,128,dtype=torch.bfloat16);k=q.clone();v=q.clone();g=-torch.ones(2,2,128);b=torch.ones(2,2);s=torch.zeros(2,2,128,128)
for idx,cu,rows,reason in [(torch.tensor([0,0],dtype=torch.int32),torch.tensor([0,1,2],dtype=torch.int32),32,'duplicate live slot'),(torch.tensor([2],dtype=torch.int32),torch.tensor([0,2],dtype=torch.int32),32,'invalid slot'),(torch.tensor([0],dtype=torch.int32),torch.tensor([0,2],dtype=torch.int32),24,'invalid block')]:
 try: torch.ops.kda_cpu_resources.short(q,k,v,g,b,s,idx,cu,rows)
 except RuntimeError: checks.append(dict(kind='rejection',reason=reason))
 else: raise AssertionError(reason)
paths=[Path(__file__),R/'research/kda_system/kda_cpu_resources.cpp',R/'.cache/torch_extensions/kda_cpu_resources/kda_cpu_resources.so']
receipt=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),checks=checks,numerical_checks=len(checks),scope='Numerical only; exact gate/recurrence equivalence, strided QKV, multiple/empty/skipped requests, nonzero states and live-slot ownership.',hashes={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
(O/'validation.json').write_text(json.dumps(receipt,indent=2)+'\n'); print('CPU RESOURCES VALIDATED',len(checks),flush=True)
