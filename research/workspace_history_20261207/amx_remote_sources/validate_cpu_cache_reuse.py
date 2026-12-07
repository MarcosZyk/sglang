"""Check normalized-input reuse and runtime grain against verified recurrence."""
from pathlib import Path
import datetime,hashlib,json,os
assert Path('/.dockerenv').exists()
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
R=Path('/workspace');O=R/'reports/kda_system/cpu_resources_20261109';torch.manual_seed(202611091);checks=[]
for n in ['kda_cpu_resources','kda_cpu_cache_reuse']:torch.ops.load_library(str(R/'.cache/torch_extensions'/n/(n+'.so')))
for lengths,H in [([1],1),([2],1),([4],1),([8],1),([16],1),([0,1,16],3),([16,4,8],32),([1]*8,32)]:
 T=sum(lengths);B=len(lengths)
 q=torch.randn(T,H*2,128,dtype=torch.bfloat16)[:,::2,:];k=torch.randn_like(q);v=torch.randn_like(q)*.1;g=-torch.rand(T,H,128)*2;b=torch.rand(T,H);initial=torch.randn(B+2,H,128,128)*.01;idx=torch.arange(B,dtype=torch.int32)
 if B>2:idx[1]=-1
 cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32);pool=initial.clone();ref=torch.ops.kda_cpu_resources.short(q,k,v,g,b,pool,idx,cu,128)[0];refstate=pool.clone()
 for rows in [16,32,64,128]:
  for grain in [0,4,16,32]:
   pool.copy_(initial);out=torch.ops.kda_cpu_cache_reuse.short(q,k,v,g,b,pool,idx,cu,rows,grain)[0]
   assert torch.equal(ref,out) and torch.equal(pool,refstate)
   checks.append(dict(lengths=lengths,heads=H,rows=rows,grain=grain,bitwise=True))
receipt=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),checks=checks,count=len(checks),hashes={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),R/'research/kda_system/kda_cpu_cache_reuse.cpp',R/'.cache/torch_extensions/kda_cpu_cache_reuse/kda_cpu_cache_reuse.so']},scope='Numerical only,128 exact output/state checks; strided Q, nonzero state, multiple/empty/skipped requests and grain controls.')
(O/'reuse_validation.json').write_text(json.dumps(receipt,indent=2)+'\n');print('REUSE VALIDATED',len(checks),flush=True)
