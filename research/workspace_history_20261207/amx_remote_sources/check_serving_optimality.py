from pathlib import Path
import os,json,math,hashlib
assert Path('/.dockerenv').exists()
from balanced_affinity import configure
cpus=configure(32)
import torch
torch.set_num_threads(32);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
from sglang_adapter_optimality import install,execute
kernel=install();rows=[]
from balanced_affinity import verify
verify(32,cpus)
def err(x,y):
 d=x.double()-y.double();return {'max_abs':float(d.abs().max()) if d.numel() else 0.,'normalized_rms':float(d.square().mean().sqrt()/y.double().square().mean().sqrt().clamp_min(1e-12)),'finite':bool(x.isfinite().all())}
def oracle(q,k,v,g,b,state,idx,cu):
 D=128;qn=q.double();kn=k.double();qn=qn/(qn.square().sum(-1,keepdim=True)+1e-6).sqrt()/math.sqrt(D);kn=kn/(kn.square().sum(-1,keepdim=True)+1e-6).sqrt();out=torch.zeros_like(q,dtype=torch.double);pool=state.double().clone()
 for n,slot in enumerate(idx.tolist()):
  if slot<0:continue
  s=pool[slot].transpose(-1,-2).contiguous()
  for t in range(int(cu[n]),int(cu[n+1])):
   s*=g[t].double().exp()[:,:,None];delta=b[t].double()[:,None]*(v[t].double()-torch.einsum('hk,hkv->hv',kn[t],s));s+=kn[t,:,:,None]*delta[:,None,:];out[t]=torch.einsum('hk,hkv->hv',qn[t],s)
  pool[slot]=s.transpose(-1,-2)
 return out,pool
for bound in [-5.,None]:
 for lengths,H in [([0,1,17],3),([33,65],12),([257],96)]:
  torch.manual_seed(962+sum(lengths));T=sum(lengths);proj=torch.randn(1,T,H,384,dtype=torch.bfloat16);q,k,v=proj.split(128,-1);v.mul_(.1);raw=torch.randn(1,T,H,128);beta=torch.randn(1,T,H);A=torch.randn(H);bias=torch.randn(H*128);idx=torch.arange(len(lengths),dtype=torch.int32)+1
  if len(lengths)>1:idx[-1]=-1
  cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32);initial=torch.randn(len(lengths)+3,H,128,128)*.02;pool=initial.clone();graw=raw+bias.reshape(1,1,H,128);gate=bound*(A.exp().reshape(1,1,H,1)*graw).sigmoid() if bound else -A.exp().reshape(1,1,H,1)*torch.nn.functional.softplus(graw)
  ro,rs=oracle(q[0],k[0],v[0],gate[0],beta[0].sigmoid(),initial,idx,cu)
  out=kernel.extend(q,k,v,raw,beta,ssm_states=pool,cache_indices=idx,query_start_loc=cu,A_log=A,dt_bias=bias,lower_bound=bound,beta_is_raw=True)
  active=idx[idx>=0].long();unused=[i for i in range(pool.size(0)) if i not in active.tolist()];row={'kind':'installed_extend','lengths':lengths,'heads':H,'bound':bound,'output':err(out[0],ro),'state':err(pool[active],rs[active]),'untouched':torch.equal(pool[unused],initial[unused])};assert row['output']['normalized_rms']<.02 and row['state']['normalized_rms']<.02 and row['untouched'];rows.append(row)
  # Real wrapper decode continuation, including padded -1 streams.
  B=len(lengths);q2=torch.randn(1,B,H,128,dtype=torch.bfloat16);k2=torch.randn_like(q2);v2=torch.randn_like(q2)*.1;a2=torch.randn_like(q2,dtype=torch.float32);b2=torch.randn(1,B,H);cu2=torch.arange(B+1,dtype=torch.int32);g2=a2+bias.reshape(1,1,H,128);g2=bound*(A.exp().reshape(1,1,H,1)*g2).sigmoid() if bound else -A.exp().reshape(1,1,H,1)*torch.nn.functional.softplus(g2)
  o2,s2=oracle(q2[0],k2[0],v2[0],g2[0],b2[0].sigmoid(),rs,idx,cu2);out2=kernel.decode(q2,k2,v2,a2,b2,A_log=A,dt_bias=bias,ssm_states=pool,cache_indices=idx,query_start_loc=cu2,lower_bound=bound)
  row={'kind':'installed_decode_continuation','heads':H,'bound':bound,'output':err(out2[0],o2),'state':err(pool[active],s2[active])};assert row['output']['normalized_rms']<.02 and row['state']['normalized_rms']<.02;rows.append(row)
# Split-call and future-input invariance for the canonical complete core.
H=3;T=129;torch.manual_seed(9183);q=torch.randn(T,H,128,dtype=torch.bfloat16);k=torch.randn_like(q);v=torch.randn_like(q)*.1;g=-torch.rand(T,H,128)*5;b=torch.rand(T,H);idx=torch.tensor([1],dtype=torch.int32);initial=torch.randn(3,H,128,128)*.02
for C in [16,32,64,128]:
 pool=initial.clone();whole,_=torch.ops.kda_optimality.forward(q,k,v,g,b,pool,idx,torch.tensor([0,T],dtype=torch.int32),C,8,7)
 for cut in [1,17,65]:
  parts=initial.clone();a,_=torch.ops.kda_optimality.forward(q[:cut],k[:cut],v[:cut],g[:cut].contiguous(),b[:cut].contiguous(),parts,idx,torch.tensor([0,cut],dtype=torch.int32),C,8,7);z,_=torch.ops.kda_optimality.forward(q[cut:],k[cut:],v[cut:],g[cut:].contiguous(),b[cut:].contiguous(),parts,idx,torch.tensor([0,T-cut],dtype=torch.int32),C,8,7)
  row={'kind':'continuation','chunk':C,'cut':cut,'output':err(torch.cat([a,z]),whole),'state':err(parts[1],pool[1])};assert row['output']['normalized_rms']<.02 and row['state']['normalized_rms']<.02;rows.append(row)
  futureg=g.clone();futureg[cut:]=-torch.rand_like(futureg[cut:])*.01;futureq=q.clone();futureq[cut:]*=3;changed=initial.clone();o,_=torch.ops.kda_optimality.forward(futureq,k,v,futureg,b,changed,idx,torch.tensor([0,T],dtype=torch.int32),C,8,7)
  assert torch.equal(o[:cut],whole[:cut]);rows.append({'kind':'causal_future_invariance','chunk':C,'cut':cut,'bitwise_equal_prefix':True})
# Errors must leave the pool byte-identical.
for kwargs in [dict(output_intermediate_states=True),dict(track_state=pool),dict(replayssm_d=pool)]:
 before=pool.clone()
 try:execute(q.unsqueeze(0),k.unsqueeze(0),v.unsqueeze(0),g.unsqueeze(0),b.unsqueeze(0),states=pool,indices=idx,cu=torch.tensor([0,T],dtype=torch.int32),**kwargs);raise AssertionError('accepted unsupported mode')
 except NotImplementedError:pass
 assert torch.equal(before,pool);rows.append({'kind':'reject_before_mutation','keys':list(kwargs),'unchanged':True})
Path('reports/kda_system/optimality/serving_semantics.json').write_text(json.dumps({'complete':True,'checks':rows,'source_sha256':hashlib.sha256(Path('research/kda_system/kda_optimality.cpp').read_bytes()).hexdigest(),'scope':'Actual SGLang kernel wrappers with synthetic packed native-shaped inputs; not a server request test'},indent=2)+'\n');print('Serving semantics passed',len(rows))
