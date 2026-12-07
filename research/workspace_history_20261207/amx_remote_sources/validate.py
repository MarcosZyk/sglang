from pathlib import Path
import os,json,math,hashlib
assert Path('/.dockerenv').exists()
os.sched_setaffinity(0,range(32,48));os.environ['OMP_NUM_THREADS']='16'
import torch
torch.set_num_threads(16);torch.set_num_interop_threads(1);torch.set_grad_enabled(False);torch.ops.load_library('/workspace/.cache/torch_extensions/kda_system/kda_system.so');rows=[]
def error(x,y,atol=.005,rtol=.02):
 x=x.double();y=y.double();diff=x-y;nr=float(diff.square().mean().sqrt()/y.square().mean().sqrt().clamp_min(1e-12));return {'close':bool(torch.allclose(x,y,atol=atol,rtol=rtol)) and nr<=.02,'finite':bool(x.isfinite().all()),'max_abs':float(diff.abs().max()) if diff.numel() else 0.,'normalized_rms':nr}
for lengths,gate,H,padded in [([0,1,17],'weak',2,False),([33,65],'strong',3,True),([97],'mixed',12,False),([257],'slow',2,False),([1025],'mixed',2,False)]:
 torch.manual_seed(9271+sum(lengths));T=sum(lengths);D=128;q=torch.randn(T,H,D,dtype=torch.bfloat16);k=torch.randn_like(q);v=torch.randn_like(q)*.1;g=-torch.rand(T,H,D)*(.05 if gate=='weak' else 5 if gate in ['strong','mixed'] else 1e-5)
 if gate=='mixed':g[:,:,:32]=-torch.rand(T,H,32)*1e-5
 b=torch.rand(T,H);idx=torch.arange(len(lengths),dtype=torch.int32)+1
 if padded:idx[-1]=-1
 cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32);state=torch.randn(len(lengths)+3,H,D,D)*.02;qn=q.double();kn=k.double();qn=qn/(qn.square().sum(-1,keepdim=True)+1e-6).sqrt()/math.sqrt(D);kn=kn/(kn.square().sum(-1,keepdim=True)+1e-6).sqrt();reference=torch.zeros(T,H,D,dtype=torch.double);final=state.double().clone()
 for n,slot in enumerate(idx.tolist()):
  if slot<0:continue
  s=final[slot].transpose(-1,-2).contiguous()
  for t in range(int(cu[n]),int(cu[n+1])):
   s*=g[t].double().exp()[:,:,None];delta=b[t].double()[:,None]*(v[t].double()-torch.einsum('hk,hkv->hv',kn[t],s));s+=kn[t,:,:,None]*delta[:,None,:];reference[t]=torch.einsum('hk,hkv->hv',qn[t],s)
  final[slot]=s.transpose(-1,-2)
 for mode in [0,1,2,3,4,5,6,7,8]:
  for C in [16,32,64] if mode not in [2,3,6,7] else [32]:
   pool=state.clone();out,updated=torch.ops.kda_system.forward(q,k,v,g,b,pool,idx,cu,C,mode)
   active=set(x for x in idx.tolist() if x>=0);untouched=[i for i in range(state.size(0)) if i not in active];row={'op':'forward','lengths':lengths,'H':H,'gate':gate,'mode':mode,'chunk':C,'output':error(out,reference),'state':error(updated,final),'alias':updated.data_ptr()==pool.data_ptr(),'untouched':bool(torch.equal(pool[untouched],state[untouched]))};assert row['output']['close'] and row['state']['close'] and row['alias'] and row['untouched'],row;rows.append(row)
 # Outgoing-state only oracle; delta is an independent stage input.
 normalized=kn.float().contiguous();deltas=torch.randn(T,H,D)*.05;alpha=g.exp();target=state.double().clone()
 for n,slot in enumerate(idx.tolist()):
  if slot<0:continue
  lo,hi=int(cu[n]),int(cu[n+1]);gg=alpha[lo:hi].double().log();tail=gg.flip(0).cumsum(0).flip(0)-gg;s=target[slot].transpose(-1,-2)*gg.sum(0).exp()[:,:,None]+torch.einsum('thk,thv->hkv',normalized[lo:hi].double()*tail.exp(),deltas[lo:hi].double());target[slot]=s.transpose(-1,-2)
 for mode in [0,1,2,3]:
  for C in [16,32,64]:
   pool=state.clone();updated=torch.ops.kda_system.update(normalized,deltas,alpha,pool,idx,cu,C,mode);row={'op':'update','lengths':lengths,'H':H,'gate':gate,'mode':mode,'chunk':C,'state':error(updated,target),'alias':updated.data_ptr()==pool.data_ptr(),'untouched':bool(torch.equal(pool[untouched],state[untouched]))};assert row['state']['close'] and row['alias'] and row['untouched'],row;rows.append(row)
# Pre-mutation duplicate rejection.
before=state.clone()
try:torch.ops.kda_system.forward(q,k,v,g,b,state,torch.tensor([1,1],dtype=torch.int32),torch.tensor([0,1,T],dtype=torch.int32),32,0);raise AssertionError('accepted duplicate')
except RuntimeError as e:assert 'independent' in str(e)
assert torch.equal(before,state)
result={'complete':True,'checks':rows,'duplicate_rejected_before_mutation':True,'source_sha256':hashlib.sha256(Path('research/kda_system/kda_system.cpp').read_bytes()).hexdigest(),'scope':'Synthetic correctness against independent FP64 recurrence/analytical stage oracle. No trained quality.'};Path('reports/kda_system/correctness.json').write_text(json.dumps(result,indent=2)+'\n');print('Passed',len(rows),'checks')
