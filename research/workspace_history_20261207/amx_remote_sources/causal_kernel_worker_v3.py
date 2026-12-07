"""Matched source-copy/core and dispatch controls; independent process per setting."""
from pathlib import Path
import argparse,datetime,hashlib,json,math,os,random,resource,statistics,time
assert Path('/.dockerenv').exists()
p=argparse.ArgumentParser();p.add_argument('--cores',type=int,required=True);p.add_argument('--rep',type=int,required=True);p.add_argument('--wait',choices=['default','PASSIVE'],required=True);p.add_argument('--validate',action='store_true');a=p.parse_args()
R=Path('/workspace');O=R/'reports/kda_system/causal_diagnosis_20261109/kernel_retry_v3';plan=json.loads((O/'kernel_plan.json').read_text());ph=hashlib.sha256((O/'kernel_plan.json').read_bytes()).hexdigest()
for rel,h in plan['hashes'].items():assert hashlib.sha256((R/rel).read_bytes()).hexdigest()==h,rel
if a.validate:
 assert a.cores==1 and len(os.sched_getaffinity(0))==1;cpus=sorted(os.sched_getaffinity(0))
else:
 from balanced_affinity_causal import configure,verify
 cpus=configure(a.cores)
 if a.wait=='default':os.environ.pop('OMP_WAIT_POLICY',None)
 else:os.environ['OMP_WAIT_POLICY']=a.wait
import torch
torch.set_num_threads(a.cores);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
for n in ['kda_system','kda_optimality','causal_diagnosis_v3']:torch.ops.load_library(str(R/'.cache/torch_extensions'/n/(n+'.so')))
affinity=dict(cpus=cpus) if a.validate else verify(a.cores,cpus)
rng=random.Random(plan['seed']+a.rep);torch.manual_seed(plan['seed']);rows=[]
path=O/('kernel_validation.json' if a.validate else f'kernel_c{a.cores}_{a.wait}_r{a.rep}.json');assert not path.exists()
env_keys=['OMP_WAIT_POLICY','GOMP_SPINCOUNT','OMP_THREAD_LIMIT','OMP_NUM_THREADS','MKL_NUM_THREADS','OMP_PLACES','OMP_PROC_BIND']
cgroup_dir=Path('/sys/fs/cgroup/cpu')
def cpu_environment():
 return {n:(cgroup_dir/n).read_text() for n in ['cpu.cfs_quota_us','cpu.cfs_period_us','cpu.stat'] if (cgroup_dir/n).exists()}
record=dict(cpu_environment_before=cpu_environment(),environment={k:os.environ.get(k) for k in env_keys},complete=False,cores=a.cores,rep=a.rep,wait=a.wait,plan_sha256=ph,affinity=affinity,rows=rows,scope=plan['scope'])
def save():path.write_text(json.dumps(record,indent=2)+'\n')
def measure(calls,reset):
 if a.validate:return {}
 cal={};orders=[];times={n:[] for n in calls};usage={n:[] for n in calls}
 order=list(calls);rng.shuffle(order)
 for n in order:
  samples=[]
  for _ in range(3):
   reset();t=time.perf_counter_ns();calls[n]();samples.append((time.perf_counter_ns()-t)/1e6)
  cal[n]=samples
 count=max(1,min(128,math.ceil(plan['window_ms']/max(statistics.median(x) for x in cal.values()))))
 for _ in range(plan['windows']):
  order=list(calls);rng.shuffle(order);orders.append(order)
  for n in order:
   reset();u0=resource.getrusage(resource.RUSAGE_SELF);t=time.perf_counter_ns()
   for _ in range(count):calls[n]()
   elapsed=(time.perf_counter_ns()-t)/1e6;u1=resource.getrusage(resource.RUSAGE_SELF)
   times[n].append(elapsed/count)
   usage[n].append(dict(cpu_ms=((u1.ru_utime+u1.ru_stime)-(u0.ru_utime+u0.ru_stime))*1000/count,voluntary=(u1.ru_nvcsw-u0.ru_nvcsw)/count,involuntary=(u1.ru_nivcsw-u0.ru_nivcsw)/count,window_elapsed_ms=elapsed))
 return dict(count=count,orders=orders,calibration_ms=cal,variants={n:dict(windows_ms=x,median_ms=statistics.median(x),usage=usage[n]) for n,x in times.items()})
for case in plan['cases']:
 lengths,H=case['lengths'],case['heads'];T=sum(lengths);B=len(lengths)
 if case.get('trace'):
  x=torch.load(R/case['trace'],weights_only=True);q,k,v,g,beta=[x[n][:T] for n in ['q','k','v','g','beta']];initial=x['pool'].clone();idx=x['idx'];assert B==1 and q.shape==(T,H,128)
 else:
  q=torch.randn(T,H,128,dtype=torch.bfloat16);k=torch.randn_like(q);v=torch.randn_like(q)*.1;g=-torch.rand(T,H,128)*2;beta=torch.rand(T,H);initial=torch.randn(B+1,H,128,128)*.01;idx=torch.arange(B,dtype=torch.int32)
 cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32);pool=initial.clone()
 def reset():pool.copy_(initial)
 def original_base():return torch.ops.kda_system.forward(q,k,v,g,beta,pool,idx,cu,32,7)
 def original_opt():return torch.ops.kda_optimality.forward(q,k,v,g,beta,pool,idx,cu,32,7,7)
 calls={'original_base_A':original_base,'original_base_B':original_base,'original_opt':original_opt}
 for flags in [0,1,2,4,7]:calls['source_flags'+str(flags)]=lambda f=flags:torch.ops.causal_diagnosis.forward(q,k,v,g,beta,pool,idx,cu,32,7,f,False)
 for flags in [0,7]:calls['profile_flags'+str(flags)]=lambda f=flags:torch.ops.causal_diagnosis.forward(q,k,v,g,beta,pool,idx,cu,32,7,f,True)
 reset();ref=original_base()[0].clone();refstate=pool.clone()
 for n,call in calls.items():
  reset();out=call()[0];assert torch.equal(out,ref) and torch.equal(pool,refstate),n
 row=dict(case=case['name'],heads=H,lengths=lengths,bitwise_all=True,**measure(calls,reset));rows.append(row);save()
 if not a.validate:
  prof={}
  for flags in [0,7]:
   profiles=[]
   for _ in range(5):
    reset();out,_,stats=torch.ops.causal_diagnosis.forward(q,k,v,g,beta,pool,idx,cu,32,7,flags,True)
    st=stats.tolist();active=[z for z in st[1:] if z[15]];assert active
    critical=max(active,key=lambda z:z[0]);assert sum(critical[2:10])<=critical[0]+1000
    profiles.append(dict(caller=st[0],active_callbacks=len(active),critical_callback=critical,all_callbacks=active))
   prof[str(flags)]=profiles
  row['profiles']=prof;save();print('CAUSAL CORE',a.cores,a.wait,a.rep,case['name'],{n:round(x['median_ms'],4) for n,x in row['variants'].items()},flush=True)
for tasks in [32,96,256]:
 calls={}
 for grain in [0,4,16,32,256]:
  for scratch in [0,1,2,3]:calls[f'g{grain}_s{scratch}']=lambda g=grain,s=scratch:torch.ops.causal_diagnosis.overhead(tasks,g,s,False)
 for name,call in calls.items():
  st=call();assert st.shape==(tasks+1,16) and torch.isfinite(st).all()
  grain=int(name.split('_')[0][1:]);scratch=int(name.split('_')[1][1:])
  sp=torch.ops.causal_diagnosis.overhead(tasks,grain,scratch,True);assert (sp[1:,15]>0).any() and torch.isfinite(sp).all()
 row=dict(case='dispatch_only',tasks=tasks,**measure(calls,lambda:None));rows.append(row);save()
 if not a.validate:
  profiles={n:torch.ops.causal_diagnosis.overhead(tasks,int(n.split('_')[0][1:]),int(n.split('_')[1][1:]),True).tolist() for n in calls}
  row['profiles']=profiles;save();print('CAUSAL DISPATCH',a.cores,a.wait,a.rep,tasks,flush=True)
record['cpu_environment_after']=cpu_environment();record['complete']=True;record['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save();print('CAUSAL WORKER COMPLETE',a.cores,a.wait,a.rep,flush=True)
