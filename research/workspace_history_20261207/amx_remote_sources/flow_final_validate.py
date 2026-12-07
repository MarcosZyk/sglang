"""Bitwise state/output, geometry, output lifetime and concurrent-call gates."""
from pathlib import Path
import json,os,hashlib,concurrent.futures
assert Path('/.dockerenv').exists()
from balanced_affinity import configure,verify
cpus=configure(64)
import torch
torch.set_num_threads(64);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
R=Path('/workspace');torch.ops.load_library(str(R/'.cache/torch_extensions/kda_flow/kda_flow.so'));verify(64,cpus)
x=torch.load(R/'reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt',weights_only=True)
rows=[]
for lengths,idx_values in [([17,33,16,0],[2,0,-1,1]),([1,3,16,0],[2,0,1,-1]),([1286],[0])]:
 T=sum(lengths);N=len(lengths);cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32);idx=torch.tensor(idx_values,dtype=torch.int32)
 q,k,v,g,b=[x[n][:T].contiguous() for n in ['q','k','v','g','beta']]
 # Deliberate noncompact token/head strides, retaining contiguous channels.
 views=[]
 for z in [q,k,v]:
  backing=torch.empty(T,35,128,dtype=torch.bfloat16);backing[:,:32].copy_(z);views.append(backing[:,:32])
 q,k,v=views
 initial=torch.randn(N+3,32,128,128)*.01
 calls={'balanced':lambda s:torch.ops.kda_flow.balanced(q,k,v,g,b,s,idx,cu,32,7,31)}
 if max(lengths)<=16:
  for workers in [8,16,32]:calls['pool'+str(workers)]=lambda s,p=workers:torch.ops.kda_flow.decode_pool(q,k,v,g,b,s,idx,cu,128,p,0)
 def baseline(s):return torch.ops.kda_flow.reference(q,k,v,g,b,s,idx,cu,32,7,31)
 refstate=initial.clone();refs=[baseline(refstate)[0].clone() for _ in range(32)]
 for name,call in calls.items():
  s=initial.clone();outs=[call(s)[0].clone() for _ in range(32)];assert torch.equal(torch.stack(outs),torch.stack(refs)) and torch.equal(s,refstate),(lengths,name)
  s=initial.clone();live=call(s)[0];snapshot=live.clone();call(s);assert torch.equal(live,snapshot)
  states=[initial.clone(),initial.clone()]
  with concurrent.futures.ThreadPoolExecutor(2) as ex:results=list(ex.map(lambda p:call(p)[0].clone(),states))
  assert all(torch.equal(z,refs[0]) for z in results)
  rows.append(dict(lengths=lengths,idx=idx_values,variant=name,bitwise32=True,noncompact_strides=True,ownership=True,concurrent_calls=True))
out=R/'reports/kda_system/flow_exploration_20261110/final_validation.json';out.write_text(json.dumps(dict(complete=True,rows=rows,library_sha256=hashlib.sha256((R/'.cache/torch_extensions/kda_flow/kda_flow.so').read_bytes()).hexdigest()),indent=2)+'\n')
print('FINAL VALIDATION PASS',len(rows),flush=True)
