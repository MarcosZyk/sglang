"""Frozen execution policy, complete KDA timings and real ATen team transitions."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,random,resource,statistics,time
assert Path('/.dockerenv').exists()
p=argparse.ArgumentParser();p.add_argument('--cores',type=int,default=64);p.add_argument('--rep',type=int,default=0);a=p.parse_args()
R=Path('/workspace');O=R/'reports/kda_system/flow_exploration_20261110'
plan=json.loads((O/'final_plan.json').read_text())
for rel,h in plan['hashes'].items():assert hashlib.sha256((R/rel).read_bytes()).hexdigest()==h,rel
from balanced_affinity import configure,verify
cpus=configure(a.cores)
import torch
torch.set_num_threads(a.cores);torch.set_num_interop_threads(1);torch.set_grad_enabled(False);torch.ops.load_library(str(R/'.cache/torch_extensions/kda_flow/kda_flow.so'))
affinity=verify(a.cores,cpus);x=torch.load(R/'reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt',weights_only=True)
mapping={};setup={}
for p in [8,16,32]:
 t=time.perf_counter_ns();mapping[p]=torch.ops.kda_flow.mapping_pool(p).tolist();setup[p]=dict(cold_setup_wall_ms=(time.perf_counter_ns()-t)/1e6,worker_construction_ns=torch.ops.kda_flow.pool_setup_ns(p))
 assert all(z[2]==z[1] and z[3]==1 for z in mapping[p]) and sorted(z[2] for z in mapping[p])==sorted(cpus[:p])
rows=[];rng=random.Random(plan['seed']+a.rep+a.cores)
record=dict(complete=False,cores=a.cores,rep=a.rep,rows=rows,affinity=affinity,pool_mapping=mapping,pool_setup=setup,plan_sha256=hashlib.sha256((O/'final_plan.json').read_bytes()).hexdigest(),scope=plan['scope'])
out=O/f'final_c{a.cores}_r{a.rep}.json';assert not out.exists()
def save():out.write_text(json.dumps(record,indent=2)+'\n')
def measure(calls,reset,count,condition,trigger):
 samples={n:[] for n in calls};orders=[]
 for n,call in calls.items():
  reset()
  for j in range(3):call(j)
 for win in range(plan['windows']):
  order=list(calls);rng.shuffle(order);orders.append(order)
  for name in order:
   reset();core=[];cycles=[];u=resource.getrusage(resource.RUSAGE_SELF)
   for j in range(count):
    if condition=='torch_transition':trigger()
    begin=time.perf_counter_ns();calls[name](j);end=time.perf_counter_ns()
    if condition=='torch_transition':trigger();cycle_end=time.perf_counter_ns();cycles.append((cycle_end-begin)/1e6)
    core.append((end-begin)/1e6)
   v=resource.getrusage(resource.RUSAGE_SELF)
   samples[name].append(dict(core_ms=statistics.median(core),cycle_ms=statistics.median(cycles) if cycles else None,all_core_ms=core,minflt=(v.ru_minflt-u.ru_minflt)/count,system_cpu_ms=(v.ru_stime-u.ru_stime)*1000/count,cpu_ms=((v.ru_utime+v.ru_stime)-(u.ru_utime+u.ru_stime))*1000/count))
 return dict(count=count,condition=condition,orders=orders,variants={n:dict(median_core_ms=statistics.median(z['core_ms'] for z in samples),median_cycle_ms=statistics.median(z['cycle_ms'] for z in samples) if condition=='torch_transition' else None,windows=samples) for n,samples in samples.items()})
prefills=plan['prefill_cases'] if a.cores==64 else [plan['prefill_cases'][-1]]
for case in prefills:
 lengths=case['lengths'];T=sum(lengths);N=len(lengths);ix=torch.arange(T)%4096;q,k,v,g,b=[x[n][ix].contiguous() for n in ['q','k','v','g','beta']]
 torch.manual_seed(plan['seed']);initial=torch.randn(N+2,32,128,128)*.01;pool=initial.clone();idx=torch.arange(N,dtype=torch.int32);cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32)
 def reset():pool.copy_(initial)
 def base(j):return torch.ops.kda_flow.reference(q,k,v,g,b,pool,idx,cu,32,7,31)
 def balanced(j):return torch.ops.kda_flow.balanced(q,k,v,g,b,pool,idx,cu,32,7,31)
 reset();ref=base(0)[0].clone();rs=pool.clone();reset();z=balanced(0)[0];assert torch.equal(z,ref) and torch.equal(pool,rs)
 calls=dict(baseline_A=base,baseline_B=base,balanced=balanced)
 row=dict(boundary='complete_prefill_KDA',case=case,heads=32,bitwise=True,**measure(calls,reset,3,'warm',lambda:None));rows.append(row);save()
 print('FINAL PREFILL',a.cores,a.rep,case['name'],{n:round(z['median_core_ms'],4) for n,z in row['variants'].items()},flush=True)
 del q,k,v,g,b,pool,initial,ref,rs
batches=[1,4,8] if a.cores==64 else [4]
trigger_data=torch.ones(1<<20,dtype=torch.float32)
def trigger():torch.add(trigger_data,1.,out=trigger_data)
for B in batches:
 q,k,v,g,b=[x[n][:B].contiguous() for n in ['q','k','v','g','beta']];idx=torch.arange(B,dtype=torch.int32);cu=torch.arange(B+1,dtype=torch.int32)
 selected=plan['decode_workers'][str(B)]
 for layers in ([1,20] if a.cores==64 else [20]):
  torch.manual_seed(plan['seed']);initial=torch.randn(layers,B+1,32,128,128)*.01;pool=initial.clone()
  def reset():pool.copy_(initial)
  def base(j):return torch.ops.kda_flow.reference(q,k,v,g,b,pool[j%layers],idx,cu,32,7,31)
  def resident(j):return torch.ops.kda_flow.decode_pool(q,k,v,g,b,pool[j%layers],idx,cu,128,selected,0)
  reset();ref=[base(j)[0].clone() for j in range(layers)];rs=pool.clone();reset();new=[resident(j)[0].clone() for j in range(layers)];assert torch.equal(torch.stack(ref),torch.stack(new)) and torch.equal(pool,rs)
  for condition in ['warm','torch_transition']:
   calls=dict(baseline_A=base,baseline_B=base,resident=resident)
   row=dict(boundary='complete_decode_KDA',B=B,layers=layers,heads=32,workers=selected,state_bytes=layers*(B+1)*32*128*128*4,bitwise=True,**measure(calls,reset,60 if layers==1 else 40,condition,trigger));rows.append(row);save()
   print('FINAL DECODE',a.cores,a.rep,B,layers,condition,{n:round(z['median_core_ms'],5) for n,z in row['variants'].items()},'cycle',{n:None if z['median_cycle_ms'] is None else round(z['median_cycle_ms'],5) for n,z in row['variants'].items()},flush=True)
  del pool,initial,ref,rs,new
 del q,k,v,g,b
record['complete']=True;record['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save();print('FINAL WORKER COMPLETE',a.cores,a.rep,flush=True)
