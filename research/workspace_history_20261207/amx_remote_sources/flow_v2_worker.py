"""V2 single-factor output-touch/workspace controls, then fixed decode teams."""
from pathlib import Path
import argparse,hashlib,json,math,os,random,resource,statistics,time,datetime
assert Path('/.dockerenv').exists()
p=argparse.ArgumentParser();p.add_argument('--cores',type=int,default=64);p.add_argument('--rep',type=int,default=0);a=p.parse_args()
R=Path('/workspace');O=R/'reports/kda_system/flow_exploration_20261110'
from balanced_affinity import configure,verify
cpus=configure(a.cores)
import torch
torch.set_num_threads(a.cores);torch.set_num_interop_threads(1);torch.set_grad_enabled(False);torch.ops.load_library(str(R/'.cache/torch_extensions/kda_flow/kda_flow.so'))
affinity=verify(a.cores,cpus);x=torch.load(R/'reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt',weights_only=True)
mapping={p:torch.ops.kda_flow.mapping(p).tolist() for p in [8,16,32,64] if p<=a.cores}
for p,m in mapping.items():assert all(z[1]==1 and z[2]==p for z in m) and sorted(z[0] for z in m)==sorted(cpus[:p]),(p,m)
rows=[];rng=random.Random(202611120+a.rep);record=dict(complete=False,cores=a.cores,rep=a.rep,rows=rows,affinity=affinity,mapping=mapping,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),library_sha256=hashlib.sha256((R/'.cache/torch_extensions/kda_flow/kda_flow.so').read_bytes()).hexdigest(),scope='Exploratory v2. Same pre-touched fresh output and same math on all main arms. Empty/page-touch and raw prepared allocation are explicit single-factor controls. Trained4096 activation rows repeated to ServeGen-selected geometry.')
out=O/f'pilot_v2_c{a.cores}_r{a.rep}.json';assert not out.exists()
def save():out.write_text(json.dumps(record,indent=2)+'\n')
def measure(calls,reset):
 times={n:[] for n in calls};uses={n:[] for n in calls};cal={};orders=[]
 for n,f in calls.items():
  z=[]
  for _ in range(3):reset();t=time.perf_counter_ns();f();z.append((time.perf_counter_ns()-t)/1e6)
  cal[n]=z
 count=max(1,min(256,math.ceil(40/max(statistics.median(z) for z in cal.values()))))
 for _ in range(7):
  order=list(calls);rng.shuffle(order);orders.append(order)
  for n in order:
   reset();u=resource.getrusage(resource.RUSAGE_SELF);t=time.perf_counter_ns()
   for _ in range(count):calls[n]()
   elapsed=(time.perf_counter_ns()-t)/1e6/count;v=resource.getrusage(resource.RUSAGE_SELF)
   times[n].append(elapsed);uses[n].append(dict(minflt=(v.ru_minflt-u.ru_minflt)/count,cpu_ms=((v.ru_utime+v.ru_stime)-(u.ru_utime+u.ru_stime))*1000/count))
 return dict(count=count,orders=orders,calibration_ms=cal,variants={n:dict(median_ms=statistics.median(z),windows_ms=z,usage=uses[n]) for n,z in times.items()})
cases=[('prefill_L326',[326]),('prefill_L1286',[1286]),('prefill_L6843',[6843]),('prefill_B4_equal',[1286]*4),('prefill_B8_equal',[1286]*8),('prefill_B4_ragged',[326,624,1286,2908])]
cases += [('decode_B'+str(b),[1]*b) for b in [1,4,8]]
for name,lengths in cases:
 T=sum(lengths);N=len(lengths);ix=torch.arange(T)%4096;q,k,v,g,b=[x[n][ix].contiguous() for n in ['q','k','v','g','beta']]
 torch.manual_seed(20261110);initial=torch.randn(N+2,32,128,128)*.01;pool=initial.clone();idx=torch.arange(N,dtype=torch.int32);cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32)
 def reset():pool.copy_(initial)
 def baseline():return torch.ops.kda_flow.reference(q,k,v,g,b,pool,idx,cu,32,7,31)
 calls=dict(baseline_A=baseline,baseline_B=baseline)
 if name.startswith('prefill'):
  for W in [8,32]:
   for RV in [128,64]:
    calls[f'window{W}_rows{RV}_raw']=lambda w=W,r=RV:torch.ops.kda_flow.prefill_raw(q,k,v,g,b,pool,idx,cu,32,w,r)
  calls['window8_rows64_cleared']=lambda:torch.ops.kda_flow.prefill(q,k,v,g,b,pool,idx,cu,32,8,64)
  if name in ['prefill_L6843','prefill_B4_ragged']:
   for mode in [1,2]:calls['output_mode'+str(mode)]=lambda m=mode:torch.ops.kda_flow.reference_output(q,k,v,g,b,pool,idx,cu,32,7,31,m)
 else:
  for workers in [8,16,32,a.cores]:
   calls[f'workers{workers}_head']=lambda p=workers:torch.ops.kda_flow.decode(q,k,v,g,b,pool,idx,cu,128,p,0)
  calls['workers8_split']=lambda:torch.ops.kda_flow.decode(q,k,v,g,b,pool,idx,cu,64,8,0)
  calls['workers8_shared']=lambda:torch.ops.kda_flow.decode(q,k,v,g,b,pool,idx,cu,64,8,1)
 reset();ref=baseline()[0].clone();state_ref=pool.clone()
 for n,f in calls.items():reset();o=f()[0];assert torch.equal(o,ref) and torch.equal(pool,state_ref),(name,n)
 row=dict(case=name,lengths=lengths,bitwise_all=True,**measure(calls,reset));rows.append(row);save()
 print('FLOW V2',name,{n:round(z['median_ms'],5) for n,z in row['variants'].items()},flush=True)
 del q,k,v,g,b,pool,initial,ref,state_ref
record['complete']=True;record['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save();print('FLOW V2 COMPLETE',flush=True)
