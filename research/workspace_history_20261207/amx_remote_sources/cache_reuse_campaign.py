"""Single-core locality diagnostic with allocation-matched row controls."""
from pathlib import Path
import argparse,datetime,fcntl,hashlib,json,math,os,random,statistics,subprocess,sys,time
assert Path('/.dockerenv').exists()
R=Path('/workspace');O=R/'reports/kda_system/cpu_resources_20261109/reuse';O.mkdir(parents=True,exist_ok=True);P=O/'rows_plan.json'
p=argparse.ArgumentParser();p.add_argument('--rep',type=int);p.add_argument('--freeze',action='store_true');a=p.parse_args()
if a.freeze:
 assert not P.exists()
 files=[Path(__file__),R/'research/kda_system/kda_cpu_cache_reuse.cpp',R/'.cache/torch_extensions/kda_cpu_cache_reuse/kda_cpu_cache_reuse.so',R/'.cache/torch_extensions/kda_cpu_resources/kda_cpu_resources.so',R/'.cache/torch_extensions/kda_optimality/kda_optimality.so',R/'reports/kda_system/cpu_resources_20261109/reuse_validation.json']
 plan=dict(frozen_before_timing=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),reps=[0,1,2],tokens=[1,2,4,8,16],rows=[16,32,64,128],heads=1,core=30,windows=5,target_ms=20,max_calls=512,seed=20261109,scope='Single-core normalized-input reuse mechanism diagnostic; each token normalized once, then reused across row blocks; stream128 and duplicate32 are original non-cached controls; three fresh processes; rows128 same implementation/allocation control. Not a multicore or full-model serving result. All controls evolve equal state trajectories per paired window; reset excluded and output allocation included.',hashes={str(x.relative_to(R)):hashlib.sha256(x.read_bytes()).hexdigest() for x in files})
 P.write_text(json.dumps(plan,indent=2)+'\n');print('ROW PLAN FROZEN',flush=True);sys.exit(0)
plan=json.loads(P.read_text());ph=hashlib.sha256(P.read_bytes()).hexdigest()
for rel,h in plan['hashes'].items():assert hashlib.sha256((R/rel).read_bytes()).hexdigest()==h,rel
if a.rep is None:
 with (R/'reports/servegen_evaluation/.pipeline.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  for rep in plan['reps']:
   with (O/f'rows_r{rep}.log').open('w') as log:subprocess.run([sys.executable,str(Path(__file__)),'--rep',str(rep)],check=True,stdout=log,stderr=subprocess.STDOUT)
 records=[json.loads((O/f'rows_r{rep}.json').read_text()) for rep in plan['reps']];summary=[]
 for T in plan['tokens']:
  cells=[next(z for z in r['cases'] if z['tokens']==T) for r in records]
  for name in ['row16','row32','row64','row128','stream128','duplicate32','old_full_scratch']:
   pairs=[dict(rep=r['rep'],control_ms=c['variants']['row128']['median_ms'],candidate_ms=c['variants'][name]['median_ms'],ratio=c['variants']['row128']['median_ms']/c['variants'][name]['median_ms']) for r,c in zip(records,cells)]
   summary.append(dict(tokens=T,variant=name,matched_control='row128',replicates=pairs,median_ratio=statistics.median(x['ratio'] for x in pairs),range=[min(x['ratio'] for x in pairs),max(x['ratio'] for x in pairs)]))
 out=dict(complete=True,plan_sha256=ph,rows=summary,scope=plan['scope'])
 (O/'rows_summary.json').write_text(json.dumps(out,indent=2)+'\n');print('CACHE ROW DIAGNOSTIC COMPLETE',flush=True);sys.exit(0)
assert a.rep in plan['reps'] and os.sched_getaffinity(0)=={plan['core']}
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
for n in ['kda_optimality','kda_cpu_resources','kda_cpu_cache_reuse']:torch.ops.load_library(str(R/'.cache/torch_extensions'/n/(n+'.so')))
rng=random.Random(plan['seed']+a.rep);torch.manual_seed(plan['seed']);path=O/f'rows_r{a.rep}.json';assert not path.exists()
record=dict(complete=False,rep=a.rep,plan_sha256=ph,cpu_affinity=sorted(os.sched_getaffinity(0)),cases=[])
for T in plan['tokens']:
 q=torch.randn(T,1,128,dtype=torch.bfloat16);k=torch.randn_like(q);v=torch.randn_like(q)*.1;g=-torch.rand(T,1,128)*2;beta=torch.rand(T,1);initial=torch.randn(2,1,128,128)*.01;pool=initial.clone();idx=torch.tensor([0],dtype=torch.int32);cu=torch.tensor([0,T],dtype=torch.int32)
 def reset():pool.copy_(initial)
 calls={f'row{rows}':lambda rr=rows:torch.ops.kda_cpu_cache_reuse.short(q,k,v,g,beta,pool,idx,cu,rr,0) for rows in plan['rows']}
 calls['stream128']=lambda:torch.ops.kda_cpu_resources.short(q,k,v,g,beta,pool,idx,cu,128)
 calls['duplicate32']=lambda:torch.ops.kda_cpu_resources.short(q,k,v,g,beta,pool,idx,cu,32)
 calls['old_full_scratch']=lambda:torch.ops.kda_optimality.forward(q,k,v,g,beta,pool,idx,cu,32,7,7)
 reset();ref=calls['row128']()[0].clone();refstate=pool.clone()
 for name,call in calls.items():
  reset();o=call()[0];assert torch.equal(o,ref) and torch.equal(pool,refstate),name
 order=list(calls);rng.shuffle(order);cal={}
 for name in order:
  samples=[]
  for _ in range(3):
   reset();start=time.perf_counter_ns();calls[name]();samples.append((time.perf_counter_ns()-start)/1e6)
  cal[name]=samples
 n=max(1,min(plan['max_calls'],math.ceil(plan['target_ms']/max(statistics.median(x) for x in cal.values()))));times={name:[] for name in calls};orders=[]
 for _ in range(plan['windows']):
  order=list(calls);rng.shuffle(order);orders.append(order)
  for name in order:
   reset();start=time.perf_counter_ns()
   for _ in range(n):calls[name]()
   times[name].append((time.perf_counter_ns()-start)/1e6/n)
 record['cases'].append(dict(tokens=T,bitwise_all=True,matched_calls=n,orders=orders,calibration_ms=cal,variants={name:dict(windows_ms=xx,median_ms=statistics.median(xx)) for name,xx in times.items()}))
 path.write_text(json.dumps(record,indent=2)+'\n');print('ROWS',a.rep,T,{n:round(statistics.median(x),5) for n,x in times.items()},flush=True)
record['complete']=True;record['utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();path.write_text(json.dumps(record,indent=2)+'\n')
