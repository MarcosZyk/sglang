"""Focused executor-size exploration; fixed library and same complete KDA math."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,random,resource,statistics,time
assert Path('/.dockerenv').exists()
p=argparse.ArgumentParser();p.add_argument('--rep',type=int,default=0);a=p.parse_args()
R=Path('/workspace');O=R/'reports/kda_system/flow_exploration_20261110'
F=json.loads((O/'final_plan.json').read_text())
for rel,h in F['hashes'].items():assert hashlib.sha256((R/rel).read_bytes()).hexdigest()==h,rel
from balanced_affinity import configure,verify
cpus=configure(64)
import torch
torch.set_num_threads(64);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
torch.ops.load_library(str(R/'.cache/torch_extensions/kda_flow/kda_flow.so'))
affinity=verify(64,cpus)
x=torch.load(R/'reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt',weights_only=True)
out=O/f'pool_sweep_r{a.rep}.json';assert not out.exists()
trigger_data=torch.ones(1<<20,dtype=torch.float32)
def trigger():torch.add(trigger_data,1.,out=trigger_data)
def tids():return sorted(int(p.name) for p in Path('/proc/self/task').iterdir())
for _ in range(8):trigger()
before=tids();mapping={};setup={}
for workers in [8,16,32]:
 begin=time.perf_counter_ns();mapping[workers]=torch.ops.kda_flow.mapping_pool(workers).tolist()
 setup[workers]=dict(cold_wall_ms=(time.perf_counter_ns()-begin)/1e6,constructor_ns=torch.ops.kda_flow.pool_setup_ns(workers))
 assert all(z[1]==z[2] and z[3]==1 for z in mapping[workers])
after_setup=tids()
rows=[];rng=random.Random(202611178+a.rep)
record=dict(complete=False,rep=a.rep,cores=64,rows=rows,affinity=affinity,pool_mapping=mapping,pool_setup=setup,tids_before=before,tids_after_setup=after_setup,
 library_sha256=hashlib.sha256((R/'.cache/torch_extensions/kda_flow/kda_flow.so').read_bytes()).hexdigest(),
 source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 scope='Exploratory complete-decode KDA executor-size comparison; fixed common-repair FP32 recurrence/fresh zeroed output, 20 independent state-layer rotation, real 64-thread ATen add before and after each call. B1/2/3/4/7/8; A/A and pool8/16/32. Repeated trained4096 activation rows, not native full-model workload. Selection evidence only; independent confirmation and model integration required.')
def save():out.write_text(json.dumps(record,indent=2)+'\n')
for B in [1,2,3,4,7,8]:
 q,k,v,g,b=[x[n][:B].contiguous() for n in ['q','k','v','g','beta']]
 idx=torch.arange(B,dtype=torch.int32);cu=torch.arange(B+1,dtype=torch.int32)
 torch.manual_seed(202611178)
 initial=torch.randn(20,B+1,32,128,128)*.01;pool=initial.clone()
 def reset():pool.copy_(initial)
 def baseline(j):return torch.ops.kda_flow.reference(q,k,v,g,b,pool[j%20],idx,cu,32,7,31)
 calls=dict(baseline_A=baseline,baseline_B=baseline)
 for workers in [8,16,32]:
  calls[f'pool{workers}']=lambda j,w=workers:torch.ops.kda_flow.decode_pool(q,k,v,g,b,pool[j%20],idx,cu,128,w,0)
 reset();ref=[baseline(j)[0].clone() for j in range(20)];ref_state=pool.clone()
 for name,call in calls.items():
  reset();candidate=[call(j)[0].clone() for j in range(20)]
  assert torch.equal(torch.stack(candidate),torch.stack(ref)) and torch.equal(pool,ref_state),(B,name)
  reset()
  for j in range(4):trigger();call(j);trigger()
 samples={n:[] for n in calls};orders=[]
 for window in range(7):
  order=list(calls);rng.shuffle(order);orders.append(order)
  for name in order:
   reset();core=[];cycle=[];before_usage=resource.getrusage(resource.RUSAGE_SELF)
   for j in range(40):
    trigger();begin=time.perf_counter_ns();calls[name](j);end=time.perf_counter_ns();trigger();stop=time.perf_counter_ns()
    core.append((end-begin)/1e6);cycle.append((stop-begin)/1e6)
   usage=resource.getrusage(resource.RUSAGE_SELF)
   samples[name].append(dict(core_ms=statistics.median(core),cycle_ms=statistics.median(cycle),raw_core_ms=core,raw_cycle_ms=cycle,
    minflt_per_call=(usage.ru_minflt-before_usage.ru_minflt)/40,
    system_cpu_ms_per_cycle=(usage.ru_stime-before_usage.ru_stime)*1000/40,
    voluntary_switches_per_cycle=(usage.ru_nvcsw-before_usage.ru_nvcsw)/40,
    involuntary_switches_per_cycle=(usage.ru_nivcsw-before_usage.ru_nivcsw)/40))
 row=dict(B=B,H=32,D=128,layers=20,bitwise=True,orders=orders,
  variants={n:dict(median_core_ms=statistics.median(w['core_ms'] for w in ws),
   median_cycle_ms=statistics.median(w['cycle_ms'] for w in ws),windows=ws) for n,ws in samples.items()})
 rows.append(row);save()
 print('POOL SWEEP',a.rep,B,{n:round(z['median_core_ms'],5) for n,z in row['variants'].items()},
  'cycle',{n:round(z['median_cycle_ms'],5) for n,z in row['variants'].items()},flush=True)
 del q,k,v,g,b,initial,pool,ref,ref_state,candidate
record.update(complete=True,tids_after_measurement=tids(),finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
record['preexisting_tids_all_alive']=set(before).issubset(record['tids_after_measurement'])
assert record['preexisting_tids_all_alive'],'Some pre-existing process threads disappeared; inspect before attributing cause'
save();print('POOL SWEEP COMPLETE',a.rep,flush=True)
