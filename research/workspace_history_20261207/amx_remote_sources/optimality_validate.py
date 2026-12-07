"""Independent FP64 semantic checks for the isolated search-space implementation."""
from pathlib import Path
import hashlib,json,math,os
assert Path('/.dockerenv').exists()
from balanced_affinity import configure,verify
cpus=configure(32)
import torch
root=Path('/workspace');torch.set_num_threads(32);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
for name in ['kda_system','kda_optimality']:torch.ops.load_library(str(root/'.cache/torch_extensions'/name/(name+'.so')))
affinity=verify(32,cpus);rng=torch.Generator().manual_seed(847261)
def error(a,b):
 x=a.double();y=b.double();d=x-y
 return {'finite':bool(x.isfinite().all()),'normalized_rms':float(d.square().mean().sqrt()/y.square().mean().sqrt().clamp_min(1e-12)),'max_abs':float(d.abs().max())}
checks=[]
flags=[0,1,2,3,4,8,16,20,24,28]
for lengths in [[1],[17],[65],[257],[0,17,1,65]]:
 T=sum(lengths);H=3;N=len(lengths);cu=torch.tensor([0]+list(torch.tensor(lengths).cumsum(0).tolist()),dtype=torch.int32);idx=torch.arange(N,dtype=torch.int32)
 k=torch.randn(T,H,128,generator=rng)*.08;delta=torch.randn(T,H,128,generator=rng)*.1
 alpha=.92+.08*torch.rand(T,H,128,generator=rng);alpha[:,:,::3]=.35
 initial=torch.randn(N+1,H,128,128,generator=rng)*.02;ref=initial.double().clone()
 for n,(lo,hi) in enumerate(zip(cu[:-1].tolist(),cu[1:].tolist())):
  for t in range(lo,hi):ref[n]=ref[n]*alpha[t].double()[:,None,:]+delta[t].double()[:,:,None]*k[t].double()[:,None,:]
 for C in [16,32,64,128]:
  for f in flags:
   pool=initial.clone();torch.ops.kda_optimality.update(k,delta,alpha,pool,idx,cu,C,f,128,0);e=error(pool,ref);assert e['finite'] and e['normalized_rms']<.02,(lengths,C,f,e)
   if C<=64:
    old=initial.clone();torch.ops.kda_system.update(k,delta,alpha,old,idx,cu,C,0)
    assert torch.equal(pool,old),(lengths,C,f,error(pool,old))
   assert torch.equal(pool[N],initial[N]);checks.append({'boundary':'outgoing','lengths':lengths,'chunk':C,'flags':f,'rows':128,'schedule':0,'error':e,'same_chunk_primary_bitwise':C<=64})
  for rows in [16,32,64]:
   for schedule in [0,1,2]:
    pool=initial.clone();torch.ops.kda_optimality.update(k,delta,alpha,pool,idx,cu,C,28,rows,schedule);e=error(pool,ref);assert e['finite'] and e['normalized_rms']<.02 and torch.equal(pool[N],initial[N]);checks.append({'boundary':'outgoing','lengths':lengths,'chunk':C,'flags':28,'rows':rows,'schedule':schedule,'error':e})
# Full recurrence, retained nonzero state and all three orthogonal core transformations.
for lengths in [[1],[17],[65],[257],[0,17,1,65]]:
 T=sum(lengths);H=2;N=len(lengths);cu=torch.tensor([0]+list(torch.tensor(lengths).cumsum(0).tolist()),dtype=torch.int32);idx=torch.arange(N,dtype=torch.int32)
 q=torch.randn(T,H,128,generator=rng).bfloat16();k=torch.randn_like(q);v=torch.randn_like(q)
 g=(-.003-1.8*torch.rand(T,H,128,generator=rng)).contiguous();g[:,:,::3]=-.00001;beta=torch.rand(T,H,generator=rng)
 initial=torch.randn(N+1,H,128,128,generator=rng)*.015;s=initial.double().clone();qn=q.double();kn=k.double();qn=qn/(qn.square().sum(-1,keepdim=True)+1e-6).sqrt()/math.sqrt(128);kn=kn/(kn.square().sum(-1,keepdim=True)+1e-6).sqrt();out=torch.empty_like(qn)
 for n,(lo,hi) in enumerate(zip(cu[:-1].tolist(),cu[1:].tolist())):
  for t in range(lo,hi):
   s[n]*=g[t].double().exp()[:,None,:];de=beta[t].double()[:,None]*(v[t].double()-torch.einsum('hvk,hk->hv',s[n],kn[t]));s[n]+=de[:,:,None]*kn[t][:,None,:];out[t]=torch.einsum('hvk,hk->hv',s[n],qn[t])
 for C in [16,32,64,128]:
  direct=initial.clone();o,_=torch.ops.kda_optimality.forward(q,k,v,g,beta,direct,idx,cu,C,8,0)
  for tune in range(8):
   pool=initial.clone();z,_=torch.ops.kda_optimality.forward(q,k,v,g,beta,pool,idx,cu,C,8,tune);e={'state':error(pool,s),'output':error(z,out)}
   assert all(x['finite'] and x['normalized_rms']<.02 for x in e.values()),(lengths,C,tune,e)
   assert torch.equal(pool,direct) and torch.equal(z,o),'blocked conversion or paired producer changes rounding'
   assert torch.equal(pool[N],initial[N]);checks.append({'boundary':'core','lengths':lengths,'chunk':C,'tune':tune,'error':e,'bitwise_to_same_chunk':True})
# Interface: padded stream, rejection before mutation, continuation and causality.
T,H=17,2;k=torch.randn(T,H,128,generator=rng)*.1;d=torch.randn_like(k);alpha=torch.rand_like(k)*.2+.8;pool=torch.randn(3,H,128,128,generator=rng);old=pool.clone();cu=torch.tensor([0,T],dtype=torch.int32)
torch.ops.kda_optimality.update(k,d,alpha,pool,torch.tensor([-1],dtype=torch.int32),cu,32,28,32,2);assert torch.equal(pool,old)
for idx,bounds in [(torch.tensor([0,0],dtype=torch.int32),torch.tensor([0,8,T],dtype=torch.int32)),(torch.tensor([3],dtype=torch.int32),cu)]:
 try:torch.ops.kda_optimality.update(k,d,alpha,pool,idx,bounds,32,28,32,0)
 except RuntimeError:pass
 else:raise AssertionError('invalid contract accepted')
 assert torch.equal(pool,old)
# One-token recurrence is independent of chunk boundary, establishing retained-state continuation.
whole=old.clone();split=old.clone();idx=torch.tensor([0],dtype=torch.int32)
torch.ops.kda_optimality.update(k,d,alpha,whole,idx,cu,16,28,32,0)
for t in range(T):torch.ops.kda_optimality.update(k[t:t+1],d[t:t+1],alpha[t:t+1],split,idx,torch.tensor([0,1],dtype=torch.int32),16,28,32,0)
e=error(split,whole);assert e['finite'] and e['normalized_rms']<.02
receipt={'complete':True,'affinity':affinity,'checks':checks,'check_count':len(checks),'padded_untouched':True,'pre_mutation_rejection':True,'one_token_continuation':e,'source_sha256':hashlib.sha256((root/'research/kda_system/kda_optimality.cpp').read_bytes()).hexdigest(),'validator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'Independent FP64 recurrences; bitwise same-chunk conversion/producer controls; outgoing row tiling numerical agreement. No full-model quality claim.'}
r=root/'reports/kda_system/optimality';(r/'validation.json').write_text(json.dumps(receipt,indent=2)+'\n');print('OPTIMALITY KERNEL VALIDATION PASSED',len(checks),'checks')
