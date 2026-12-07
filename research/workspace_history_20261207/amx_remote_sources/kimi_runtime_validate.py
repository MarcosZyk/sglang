"""Native H32 unbounded-gate CPU bridge checked against independent FP64 recurrence."""
from pathlib import Path
import json, math, sys, torch
assert Path('/.dockerenv').exists()
sys.path.insert(0,'/workspace/research/kda_system/kimi_cpu_plugin')
import kda_runtime
kda_runtime.install()
torch.set_num_threads(4);torch.manual_seed(9321)

def oracle(q,k,v,g,beta,pool,cu):
 q=q.double();k=k.double();v=v.double();q=q/(q.square().sum(-1,keepdim=True)+1e-6).sqrt()/math.sqrt(128)
 k=k/(k.square().sum(-1,keepdim=True)+1e-6).sqrt();s=pool.double().clone();out=torch.empty_like(q)
 for n,(lo,hi) in enumerate(zip(cu[:-1].tolist(),cu[1:].tolist())):
  for t in range(lo,hi):
   s[n]=s[n]*g[t].double().exp().unsqueeze(-2)
   delta=beta[t].double().unsqueeze(-1)*(v[t]-torch.einsum('hvk,hk->hv',s[n],k[t]))
   s[n]=s[n]+delta.unsqueeze(-1)*k[t].unsqueeze(-2)
   out[t]=torch.einsum('hvk,hk->hv',s[n],q[t])
 return out.to(torch.bfloat16),s.float()

def error(actual,expected):
 d=actual.float()-expected.float()
 return dict(finite=bool(actual.isfinite().all()),normalized_rms=float(d.square().mean().sqrt()/expected.float().square().mean().sqrt().clamp_min(1e-12)),max_abs=float(d.abs().max()))
rows=[]
for lengths in [[1],[17],[129,128]]:
 T=sum(lengths);H=32;D=128
 q,k,v=[torch.randn(1,T,H,D,dtype=torch.bfloat16) for _ in range(3)]
 raw=torch.randn(1,T,H,D,dtype=torch.bfloat16);A=torch.empty(1,1,H,1).uniform_(1,16).log();bias=torch.empty(H*D).uniform_(-6,-2)
 beta=torch.randn(1,T,H,dtype=torch.bfloat16);g=-A.exp()*torch.nn.functional.softplus(raw.float()+bias.view(1,1,H,D));b=beta.float().sigmoid()
 cu=torch.tensor([0]+list(torch.tensor(lengths).cumsum(0).tolist()),dtype=torch.int32);idx=torch.arange(len(lengths),dtype=torch.int32)
 initial=torch.randn(len(lengths),H,D,D)*.1
 expected,s=oracle(q[0],k[0],v[0],g[0],b[0],initial,cu)
 results={}
 for variant in ['baseline','optimized']:
  kda_runtime.VARIANT=variant;pool=initial.clone()
  actual=kda_runtime.execute(q,k,v,raw,beta,states=pool,indices=idx,cu=cu,A_log=A,dt_bias=bias,beta_is_raw=True)[0]
  oe=error(actual,expected);se=error(pool,s)
  assert oe['finite'] and se['finite'] and oe['normalized_rms']<.02 and se['normalized_rms']<.02,(oe,se)
  results[variant]=dict(output=oe,state=se)
 rows.append(dict(lengths=lengths,heads=H,results=results))
Path('/workspace/reports/kimi_linear_e2e/kda_runtime_validation.json').write_text(json.dumps(dict(complete=True,scope='Native 32-head unbounded Kimi gate, independent FP64 recurrence; operator correctness, not model-quality evidence',cases=rows),indent=2)+'\n')
print('PASS',len(rows),'native H32 cases, both complete-core variants and canonical states')
