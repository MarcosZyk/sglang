"""Numerical follow-up preflight on one spare core; never a research timing."""
from pathlib import Path
import datetime,hashlib,json,os
assert Path('/.dockerenv').exists()
import torch
ROOT=Path('/workspace');OUT=ROOT/'reports/kda_system/experiment_followup_20261106';OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
for name in ['kda_optimality','kda_next']:torch.ops.load_library(str(ROOT/'.cache/torch_extensions'/name/(name+'.so')))
torch.manual_seed(20261106)
def error(x,y):
 d=x.double()-y.double();r=y.double()
 return {'finite':bool(x.isfinite().all()),'max_abs':float(d.abs().max()) if d.numel() else 0.,'normalized_rms':float(d.square().mean().sqrt()/r.square().mean().sqrt().clamp_min(1e-12)) if d.numel() else 0.}
checks=[]
for lengths in [[1],[17],[33],[65],[0,1,17,65],[1,1,1,1]]:
 T=sum(lengths);H=2;N=len(lengths);cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32);idx=torch.arange(N,dtype=torch.int32)
 q=torch.randn(T,H,128,dtype=torch.bfloat16);k=torch.randn_like(q);v=torch.randn_like(q)*.1;g=-torch.rand(T,H,128)*5;g[:,:,::7]=-.00001;beta=torch.rand(T,H);initial=torch.randn(N+2,H,128,128)*.01
 for C in [16,32,64,128]:
  for mode in [7,8]:
   ref=initial.clone();ro,_=torch.ops.kda_optimality.forward(q,k,v,g,beta,ref,idx,cu,C,mode,7)
   for flags in [7,15,23,31]:
    pool=initial.clone();out,_=torch.ops.kda_next.forward(q,k,v,g,beta,pool,idx,cu,C,mode,flags)
    assert torch.equal(out,ro) and torch.equal(pool,ref),(lengths,C,mode,flags,error(pool,ref))
    checks.append(dict(kind='core_bitwise',lengths=lengths,chunk=C,mode=mode,flags=flags,state=True,output=True))
# SIMD short path and mixed padded states; rejection must precede state mutation.
T,H=18,2;q=torch.randn(T,H,128,dtype=torch.bfloat16);k=torch.randn_like(q);v=torch.randn_like(q);g=-torch.rand(T,H,128);beta=torch.rand(T,H);initial=torch.randn(4,H,128,128)*.01
idx=torch.tensor([1,-1],dtype=torch.int32);cu=torch.tensor([0,1,T],dtype=torch.int32)
ref=initial.clone();ro,_=torch.ops.kda_optimality.forward(q,k,v,g,beta,ref,idx,cu,32,7,7)
pool=initial.clone();out,_=torch.ops.kda_next.forward(q,k,v,g,beta,pool,idx,cu,32,7,31);assert torch.equal(out,ro) and torch.equal(pool,ref)
checks.append(dict(kind='padded_stream',unchanged_unused_states=True,bitwise_output_and_state=True))
for bad in [torch.tensor([1,1],dtype=torch.int32),torch.tensor([4,-1],dtype=torch.int32)]:
 pool=initial.clone()
 try:torch.ops.kda_next.forward(q,k,v,g,beta,pool,bad,cu,32,7,31)
 except RuntimeError:pass
 else:raise AssertionError('Invalid state ownership accepted')
 assert torch.equal(pool,initial);checks.append(dict(kind='reject_before_mutation',indices=bad.tolist(),unchanged=True))
# Raw-gate bridge: both model gate modes, BF16/FP32, threshold/saturation and stride.
for dtype in [torch.float32,torch.bfloat16]:
 for bound in [0.,-5.]:
  for raw_beta in [False,True]:
   T,H=17,3;storage=torch.randn(T,H,256,dtype=dtype)*3;raw=storage[:,:,:128];raw[0,:,0]=-100;raw[0,:,1]=100;raw[0,:,2]=20;raw[0,:,3]=-20
   b=torch.randn(T,H,dtype=dtype)*5;A=torch.linspace(-2,2,H);bias=torch.randn(H*128)
   x=raw.float()+bias.reshape(H,128);factor=A.exp().reshape(1,H,1);gref=bound*torch.sigmoid(factor*x) if bound<0 else -factor*torch.nn.functional.softplus(x)
   bref=b.float().sigmoid() if raw_beta else b.float();gate,bet=torch.ops.kda_next.prepare(raw,b,A,bias,bound,raw_beta)
   ge=error(gate,gref);be=error(bet,bref);assert ge['finite'] and ge['normalized_rms']<1e-6 and be['finite'] and be['max_abs']<2e-7,(dtype,bound,raw_beta,ge,be)
   q=torch.randn(T,H,128,dtype=torch.bfloat16);k=torch.randn_like(q);v=torch.randn_like(q)*.1;idx=torch.tensor([0],dtype=torch.int32);cu=torch.tensor([0,T],dtype=torch.int32);initial=torch.randn(2,H,128,128)*.01
   first=initial.clone();ro,_=torch.ops.kda_optimality.forward(q,k,v,gref.contiguous(),bref.contiguous(),first,idx,cu,32,7,7)
   second=initial.clone();out,_=torch.ops.kda_next.forward(q,k,v,gate,bet,second,idx,cu,32,7,31);oe=error(out,ro);se=error(second,first)
   assert oe['finite'] and se['finite'] and oe['normalized_rms']<.02 and se['normalized_rms']<.02
   checks.append(dict(kind='raw_bridge',dtype=str(dtype),lower_bound=bound,beta_is_raw=raw_beta,gate=ge,beta=be,output=oe,state=se))
# Captured real A3B activations verify unchanged core arithmetic at a serving shape.
p=ROOT/'reports/kimi_linear_e2e/trained_text_layer0.pt';trace=torch.load(p,weights_only=True)
initial=trace['pool'];cu=trace['cu'];idx=trace['idx'];q,k,v,g,b=[trace[key] for key in ['q','k','v','g','beta']]
ref=initial.clone();ro,_=torch.ops.kda_optimality.forward(q,k,v,g,b,ref,idx,cu,32,7,7)
pool=initial.clone();out,_=torch.ops.kda_next.forward(q,k,v,g,b,pool,idx,cu,32,7,31)
assert torch.equal(ro,out) and torch.equal(ref,pool)
checks.append(dict(kind='trained_a3b_trace',tokens=q.shape[0],heads=q.shape[1],trace_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bitwise=True))
receipt=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),worker_pid=os.getpid(),affinity=sorted(os.sched_getaffinity(0)),checks=checks,check_count=len(checks),source_sha256=hashlib.sha256((ROOT/'research/kda_system/kda_next.cpp').read_bytes()).hexdigest(),binary_sha256=hashlib.sha256((ROOT/'.cache/torch_extensions/kda_next/kda_next.so').read_bytes()).hexdigest(),scope='One-core numerical preflight and captured trained-input verification. No performance claim; no running server changes.')
(OUT/'next_validation.json').write_text(json.dumps(receipt,indent=2)+'\n');print('NEXT CORE VALIDATION PASSED',len(checks),'checks',flush=True)
