"""Matched real-operand operator controls; every variant validated before timing."""
from pathlib import Path
import argparse,os,json,hashlib,datetime,time,random,resource,statistics,math
assert Path('/.dockerenv').exists()
p=argparse.ArgumentParser();p.add_argument('--cores',type=int,required=True);p.add_argument('--rep',type=int,required=True);p.add_argument('--wait',choices=['default','PASSIVE'],required=True);p.add_argument('--validate',action='store_true');a=p.parse_args()
R=Path('/workspace');O=R/'reports/kda_system/clean_diagnosis_20261109/workspace';P=O/'plan.json';plan=json.loads(P.read_text());ph=hashlib.sha256(P.read_bytes()).hexdigest()
for f,h in plan['hashes'].items():assert hashlib.sha256((R/f).read_bytes()).hexdigest()==h,f
if a.validate:cpus=sorted(os.sched_getaffinity(0));assert a.cores==1 and len(cpus)==1
else:
 from balanced_affinity_causal import configure,verify
 cpus=configure(a.cores)
if a.wait=='default':os.environ.pop('OMP_WAIT_POLICY',None)
else:os.environ['OMP_WAIT_POLICY']=a.wait
import torch
torch.set_num_threads(a.cores);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
for n in ['kda_system','kda_optimality','clean_workspace']:torch.ops.load_library(str(R/'.cache/torch_extensions'/n/(n+'.so')))
affinity={'cpus':cpus} if a.validate else verify(a.cores,cpus)
path=O/('validation.json' if a.validate else f'c{a.cores}_{a.wait}_r{a.rep}.json');assert not path.exists()
rows=[];rec=dict(complete=False,cores=a.cores,rep=a.rep,wait=a.wait,affinity=affinity,LD_PRELOAD=os.environ.get('LD_PRELOAD'),openmp_libraries=sorted(set(x.split()[-1] for x in Path('/proc/self/maps').read_text().splitlines() if any(k in x for k in ['libiomp','libgomp','libomp.']))),plan_sha256=ph,rows=rows)
def save():
 t=path.with_suffix('.tmp');t.write_text(json.dumps(rec,indent=2)+'\n');t.replace(path)
def sched():return [int(x) for x in Path('/proc/thread-self/schedstat').read_text().split()]
rng=random.Random(plan['seed']+a.rep)
for case in plan['cases']:
 T=case['length'];B=case['batch'];H=32
 x=torch.load(R/'reports/kimi_linear_e2e'/('trained_text_layer0_t4096_b1.pt' if T>1024 else 'trained_text_layer0.pt'),weights_only=True)
 q,k,v,g,beta=[torch.cat([x[n][:T]]*B,dim=0).contiguous() for n in ['q','k','v','g','beta']]
 initial=x['pool'][x['idx'][0].item():x['idx'][0].item()+1].repeat(B,1,1,1);pool=initial.clone();idx=torch.arange(B,dtype=torch.int32);cu=torch.arange(B+1,dtype=torch.int32)*T
 def reset():pool.copy_(initial)
 def original():return torch.ops.kda_system.forward(q,k,v,g,beta,pool,idx,cu,32,7)
 def old_opt():return torch.ops.kda_optimality.forward(q,k,v,g,beta,pool,idx,cu,32,7,7)
 def candidate(w,grain,parts,profile=False):return torch.ops.clean_workspace.forward(q,k,v,g,beta,pool,idx,cu,32,7,0,w,grain,parts,profile)
 configs={'source_full':(0,0,1),'source_lean':(1,0,1),'source_cached_full':(2,0,1),'source_cached_lean':(3,0,1)}
 if T<=16:
  configs.update({'lean_parts2':(1,0,2),'lean_parts3':(1,0,3),'lean_parts4':(1,0,4),'lean_parts8':(1,0,8),'lean_grain4':(1,4,1),'lean_grain16':(1,16,1),'lean_serial':(1,B*H,1)})
 calls={'original_A':original,'original_B':original,'old_opt':old_opt}
 calls.update({n:(lambda cfg=cfg:candidate(*cfg)) for n,cfg in configs.items()})
 reset();ref=original()[0].clone();refpool=pool.clone()
 for name,call in calls.items():
  # Fresh and repeated calls test every path including nonzero recurrent state.
  reset();out=call()[0];assert torch.equal(out,ref) and torch.equal(pool,refpool),(case,name,'fresh')
  out2=call()[0].clone();state2=pool.clone();reset();original();ref2=original()[0];assert torch.equal(out2,ref2) and torch.equal(state2,pool),(case,name,'continued')
 for cfg in configs.values():
  reset();z=candidate(*cfg,True);assert torch.equal(z[0],ref) and torch.equal(pool,refpool);assert torch.isfinite(z[2]).all()
 row=dict(case=case['name'],length=T,batch=B,heads=H,bitwise_fresh_and_continued=True,configs=configs,windows=[],profiles=[]);rows.append(row);save()
 if a.validate:continue
 cal=[]
 for name,call in calls.items():
  for _ in range(3):reset();t=time.perf_counter_ns();call();cal.append((time.perf_counter_ns()-t)/1e6)
 count=max(1,min(128,math.ceil(plan['window_ms']/statistics.median(cal))))
 row['calls_per_window']=count
 for window in range(plan['windows']):
  order=list(calls);rng.shuffle(order);w=dict(window=window,order=order,variants={})
  for name in order:
   reset();s0=sched();u0=resource.getrusage(resource.RUSAGE_SELF);t=time.perf_counter_ns()
   for _ in range(count):calls[name]()
   elapsed=time.perf_counter_ns()-t;u1=resource.getrusage(resource.RUSAGE_SELF);s1=sched()
   w['variants'][name]=dict(wall_ms=elapsed/1e6/count,process_cpu_ms=((u1.ru_utime+u1.ru_stime)-(u0.ru_utime+u0.ru_stime))*1000/count,main_runqueue_ms=(s1[1]-s0[1])/1e6/count,voluntary=(u1.ru_nvcsw-u0.ru_nvcsw)/count,involuntary=(u1.ru_nivcsw-u0.ru_nivcsw)/count)
  row['windows'].append(w);save()
 # Conditional clocks are separate from primary windows.
 for rep in range(4):
  order=list(configs);rng.shuffle(order)
  for name in order:
   reset();s0=sched();t=time.perf_counter_ns();z=candidate(*configs[name],True);wall=time.perf_counter_ns()-t;s1=sched();st=z[2].tolist();active=[x for x in st[1:] if x[15]]
   row['profiles'].append(dict(rep=rep,name=name,wall_ns=wall,main_schedstat_delta=[b-a for a,b in zip(s0,s1)],caller=st[0],callbacks=active));save()
 med={n:round(statistics.median(w['variants'][n]['wall_ms'] for w in row['windows']),5) for n in calls}
 print('WORKSPACE',a.cores,a.rep,case['name'],med,flush=True)
rec['complete']=True;rec['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save();print('WORKSPACE PROCESS COMPLETE',a.cores,a.rep,flush=True)
