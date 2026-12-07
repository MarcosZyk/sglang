"""Current complete KDA profile on ServeGen-selected geometry. No server changes."""
from pathlib import Path
import argparse,datetime,hashlib,json,math,os,random,resource,statistics,time
assert Path('/.dockerenv').exists()
p=argparse.ArgumentParser();p.add_argument('--cores',type=int,default=64);p.add_argument('--rep',type=int,default=0);a=p.parse_args()
R=Path('/workspace');O=R/'reports/kda_system/flow_exploration_20261110';O.mkdir(parents=True,exist_ok=True)
from balanced_affinity import configure,verify
cpus=configure(a.cores)
import torch
torch.set_num_threads(a.cores);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
for name in ['kda_optimality','kda_next','causal_diagnosis_v3']:torch.ops.load_library(str(R/'.cache/torch_extensions'/name/(name+'.so')))
affinity=verify(a.cores,cpus)
plan=json.loads((R/'reports/kda_system/servegen_minimal_v2_20261110/plan.json').read_text())
trace=R/'reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt';x=torch.load(trace,weights_only=True)
cases=[dict(name=c['case_id'],lengths=c['lengths'],source_ids=c['source_request_ids']) for c in plan['cases']]
cases += [dict(name='decode_B'+str(b),lengths=[1]*b,source_ids=[]) for b in [1,4,8]]
rng=random.Random(20261110+a.rep);rows=[]
result=dict(complete=False,cores=a.cores,rep=a.rep,affinity=affinity,rows=rows,trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),source_revision=plan['source_revision'],scope='Controlled complete-operator replay; geometry selected from ServeGen. Actual trained4096 Q/K/V/g/beta repeated to requested length, not native ServeGen payload or native long activation trace.',library_sha256={n:hashlib.sha256((R/'.cache/torch_extensions'/n/(n+'.so')).read_bytes()).hexdigest() for n in ['kda_optimality','kda_next','causal_diagnosis_v3']})
out=O/f'profile_c{a.cores}_r{a.rep}.json';assert not out.exists()
def save():out.write_text(json.dumps(result,indent=2)+'\n')
def measure(calls,reset):
 cal={};samples={n:[] for n in calls};usage={n:[] for n in calls};orders=[]
 for n,f in calls.items():
  z=[]
  for _ in range(3):reset();t=time.perf_counter_ns();f();z.append((time.perf_counter_ns()-t)/1e6)
  cal[n]=z
 count=max(1,min(128,math.ceil(25/max(statistics.median(z) for z in cal.values()))))
 for _ in range(7):
  order=list(calls);rng.shuffle(order);orders.append(order)
  for n in order:
   reset();u=resource.getrusage(resource.RUSAGE_SELF);t=time.perf_counter_ns()
   for j in range(count):calls[n]()
   elapsed=(time.perf_counter_ns()-t)/1e6/count;v=resource.getrusage(resource.RUSAGE_SELF)
   samples[n].append(elapsed);usage[n].append(dict(minflt=(v.ru_minflt-u.ru_minflt)/count,cpu_ms=((v.ru_utime+v.ru_stime)-(u.ru_utime+u.ru_stime))*1000/count))
 return dict(count=count,orders=orders,calibration=cal,variants={n:dict(median_ms=statistics.median(z),windows_ms=z,usage=usage[n]) for n,z in samples.items()})
for case in cases:
 lengths=case['lengths'];T=sum(lengths);N=len(lengths);ix=torch.arange(T)%4096
 q,k,v,g,b=[x[n][ix].contiguous() for n in ['q','k','v','g','beta']]
 torch.manual_seed(20261110);initial=torch.randn(N+1,32,128,128)*.01;pool=initial.clone();idx=torch.arange(N,dtype=torch.int32);cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32)
 def reset():pool.copy_(initial)
 def current():return torch.ops.kda_optimality.forward(q,k,v,g,b,pool,idx,cu,32,7,7)
 def focused():return torch.ops.kda_next.forward(q,k,v,g,b,pool,idx,cu,32,7,31)
 def diag():return torch.ops.causal_diagnosis.forward(q,k,v,g,b,pool,idx,cu,32,7,7,True)
 reset();ref=current()[0].clone();refstate=pool.clone()
 for f in [focused,diag]:
  reset();o=f()[0];assert torch.equal(o,ref) and torch.equal(pool,refstate),case
 row=dict(case=case,heads=32,bitwise_equivalence=True,**measure(dict(current_A=current,current_B=current,shared_focused=focused),reset))
 profiles=[]
 for _ in range(5):
  reset();t=time.perf_counter_ns();o,s,stats=diag();wall=(time.perf_counter_ns()-t)/1e6;z=stats.tolist();active=[r for r in z[1:] if r[15]];critical=max(active,key=lambda r:r[0])
  profiles.append(dict(wall_ms=wall,caller=z[0],critical_callback=critical,all_callbacks=active,callback_count=len(active),min_callback_ns=min(r[0] for r in active),max_callback_ns=max(r[0] for r in active)))
 row['profiles']=profiles;rows.append(row);save();print('FLOW PROFILE',case['name'],{n:round(z['median_ms'],4) for n,z in row['variants'].items()},'callbacks',profiles[-1]['callback_count'],flush=True)
 del q,k,v,g,b,pool,initial,ref,refstate
result['complete']=True;result['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
print('FLOW PROFILE COMPLETE',flush=True)
