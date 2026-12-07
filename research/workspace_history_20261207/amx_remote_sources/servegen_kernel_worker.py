"""Repeated-window ServeGen geometry evaluation. No model/vision/HTTP claims."""
from pathlib import Path
import argparse, os
assert Path('/.dockerenv').exists()
from balanced_affinity import configure,verify
p=argparse.ArgumentParser();p.add_argument('--cores',type=int,required=True);p.add_argument('--rep',type=int,required=True);p.add_argument('--cases',default='all');p.add_argument('--grid',action='store_true');a=p.parse_args();cpus=configure(a.cores)
import hashlib,json,math,random,statistics,time,torch
from optimality_dispatch_fast import configuration,POLICY_SHA256,work
ROOT=Path('/workspace');OUT=ROOT/'reports/servegen_evaluation';plan_path=OUT/'plan.json';plan=json.loads(plan_path.read_text());assert plan['complete'] and plan['frozen_before_new_timing']
torch.set_num_threads(a.cores);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
for n in ['kda_system','kda_optimality']:torch.ops.load_library(str(ROOT/'.cache/torch_extensions'/n/(n+'.so')))
affinity=verify(a.cores,cpus);rng=random.Random(51451+a.rep);rows=[]
selected=plan['cases'] if a.cases=='all' else [r for r in plan['cases'] if r['case_id'] in a.cases.split(',')]
assert selected
if a.cases!='all':assert set(a.cases.split(','))==set(r['case_id'] for r in selected)
from servegen_scope import SCOPE_SHA256
output=OUT/f'kernel_c{a.cores}_r{a.rep}{"_grid" if a.grid else ""}.json'
def error(x,y):
 d=x.float()-y.float();return dict(finite=bool(x.isfinite().all()),nrms=float(d.square().mean().sqrt()/y.float().square().mean().sqrt().clamp_min(1e-12)))
record=dict(complete=False,compact_scope_sha256=SCOPE_SHA256 if a.cases!='all' else None,selected_cases=[r['case_id'] for r in selected],cores=a.cores,rep=a.rep,affinity=affinity,rows=rows,plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),policy_sha256=POLICY_SHA256,extension_sha256={n:hashlib.sha256((ROOT/'.cache/torch_extensions'/n/(n+'.so')).read_bytes()).hexdigest() for n in ['kda_system','kda_optimality']},scope='Synthetic activations; ServeGen token geometries. Repeated-call windows carry state inside each window; state reset is outside timing. Loop/dispatcher included. Fixed and frozen model configurations are declared before timing. Every latency and loss retained. No vision, trained layer, generation or SGLang scheduler.',ld_preload=os.environ.get('LD_PRELOAD',''))
for ordinal,case in enumerate(selected):
 lengths=case['lengths'];H=case['heads'];D=128;T=sum(lengths);B=len(lengths);seed=410100+next(i for i,c in enumerate(plan['cases']) if c['case_id']==case['case_id']);gen=torch.Generator().manual_seed(seed)
 q=torch.randn(T,H,D,generator=gen,dtype=torch.bfloat16)*.1;k=torch.randn(T,H,D,generator=gen,dtype=torch.bfloat16)*.1;v=torch.randn(T,H,D,generator=gen,dtype=torch.bfloat16)*.1
 g=-(.01+.08*torch.rand(T,H,D,generator=gen));beta=.1+.8*torch.rand(T,H,generator=gen);alpha=g.exp().contiguous();nk=(k.float()/(k.float().square().sum(-1,keepdim=True)+1e-6).sqrt()).contiguous();delta=torch.randn(T,H,D,generator=gen)*.05
 initial=torch.randn(B+1,H,D,D,generator=gen)*.005;pool=initial.clone();idx=torch.arange(B,dtype=torch.int32);cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32);C,V=configuration(a.cores,H,tuple(lengths))
 variants=[('core_baseline','core',32,7,128),('core_optimized','core_opt',32,7,128),('out_materialized64','out',64,17,128),('out_lean64','out',64,16,128),('out_paired64','out',64,28,128),('out_model','out',C,28,V),('out_matched_lean','out',C,16,V)]
 if a.grid:
  variants=[(f'lean_C{c}_V{v}','out',c,16,v) for c in [16,32,64,128] for v in [16,32,64,128]]+[('out_model','out',C,28,V),('out_paired64','out',64,28,128)]
 def reset():pool.copy_(initial)
 def execute(z):
  _,kind,c,f,vrows=z
  if kind=='core':return torch.ops.kda_system.forward(q,k,v,g,beta,pool,idx,cu,c,f)[0]
  if kind=='core_opt':return torch.ops.kda_optimality.forward(q,k,v,g,beta,pool,idx,cu,c,f,7)[0]
  return torch.ops.kda_optimality.update(nk,delta,alpha,pool,idx,cu,c,f,vrows,0)
 reset();baseline=torch.ops.kda_system.forward(q,k,v,g,beta,pool,idx,cu,32,7)[0].clone();bs=pool.clone();checks={}
 # Independent FP64 short prefixes on all streams, including nonzero initial state.
 previous=torch.get_num_threads();torch.set_num_threads(1);prefix_checks=[]
 for n,(lo,hi) in enumerate(zip(cu[:-1].tolist(),cu[1:].tolist())):
  s=initial[n].double().clone();ref=[]
  for t in range(lo,min(lo+33,hi)):
   kt=k[t].double();kt=kt/(kt.square().sum(-1,keepdim=True)+1e-6).sqrt();qt=q[t].double();qt=qt/(qt.square().sum(-1,keepdim=True)+1e-6).sqrt()/math.sqrt(D)
   s*=alpha[t].double()[:,None,:];change=beta[t].double()[:,None]*(v[t].double()-torch.einsum('hvk,hk->hv',s,kt));s+=change[:,:,None]*kt[:,None,:];ref.append(torch.einsum('hvk,hk->hv',s,qt))
  prefix_checks.append(error(baseline[lo:lo+len(ref)],torch.stack(ref)))
 # Full independent outgoing affine equation in FP32; deltas are independent
 # synthetic stage inputs and are not claimed to come from a trained solve.
 expected=initial[:B].clone()
 for n,(lo,hi) in enumerate(zip(cu[:-1].tolist(),cu[1:].tolist())):
  for start in range(lo,hi,32):
   stop=min(start+32,hi);aa=alpha[start:stop];kk=nk[start:stop];dd=delta[start:stop];suffix=torch.flip(torch.cumprod(torch.flip(aa,[0]),0),[0])/aa
   expected[n]*=aa.prod(0)[:,None,:];expected[n]+=torch.einsum('thv,thk->hvk',dd,kk*suffix)
 torch.set_num_threads(previous)
 assert all(c['finite'] and c['nrms']<.02 for c in prefix_checks)
 first_ms={}
 for z in variants:
  reset();t=time.perf_counter_ns();actual=execute(z);first_ms[z[0]]=(time.perf_counter_ns()-t)/1e6
  e=dict(state=error(pool[:B],bs[:B] if z[1].startswith('core') else expected),untouched=torch.equal(pool[B],initial[B]))
  if z[1].startswith('core'):e['output']=error(actual,baseline)
  assert e['untouched'] and all(c['finite'] and c['nrms']<.02 for c in e.values() if isinstance(c,dict)),(case['case_id'],z,e)
  checks[z[0]]=e
  reset();execute(z)
 fastest=max(.001,min(first_ms.values()));calls=min(plan['max_calls_per_window'],max(1,math.ceil(plan['min_window_ms']/fastest)));times={z[0]:[] for z in variants};durations={z[0]:[] for z in variants};orders=[]
 for window in range(plan['windows']):
  order=variants.copy();rng.shuffle(order);orders.append([z[0] for z in order])
  for z in order:
   reset();t=time.perf_counter_ns()
   for _ in range(calls):execute(z)
   elapsed=(time.perf_counter_ns()-t)/1e6;durations[z[0]].append(elapsed);times[z[0]].append(elapsed/calls)
   assert bool(pool.isfinite().all()) and torch.equal(pool[B],initial[B])
 row=dict(case_id=case['case_id'],family=case['family'],lengths=lengths,heads=H,batch=B,total_tokens=T,request_ids=[r['request_id'] for r in case['requests']],selected=dict(chunk=C,value_rows=V,work=work(lengths,H,a.cores,C,V)),core_work=work(lengths,H,a.cores,32,128),activation_seed=seed,checks=checks,fp64_prefix_checks=prefix_checks,calls_per_window=calls,orders=orders,window_total_ms=durations,variants={k:dict(windows_ms=t,median_ms=statistics.median(t)) for k,t in times.items()},composition_labels=case.get('composition_labels'))
 rows.append(row);output.write_text(json.dumps(record,indent=2)+'\n');print('SERVEGEN KERNEL',a.cores,a.rep,case['case_id'],lengths,'C/V',C,V,'calls',calls,{k:round(statistics.median(v),3) for k,v in times.items()},flush=True)
 del q,k,v,g,beta,alpha,nk,delta,initial,pool,baseline,bs,expected
record['complete']=True;output.write_text(json.dumps(record,indent=2)+'\n')
