"""Matched common-repair baseline, prefill windows, decode task/team controls."""
from pathlib import Path
import argparse,datetime,hashlib,json,math,os,random,resource,statistics,time
assert Path('/.dockerenv').exists()
p=argparse.ArgumentParser();p.add_argument('--cores',type=int,default=64);p.add_argument('--rep',type=int,default=0);p.add_argument('--phase',choices=['validate','pilot','confirm'],default='pilot');a=p.parse_args()
R=Path('/workspace');O=R/'reports/kda_system/flow_exploration_20261110'
if a.phase=='validate': cpus=sorted(os.sched_getaffinity(0));assert len(cpus)==1
else:
 from balanced_affinity import configure,verify
 cpus=configure(a.cores)
import torch
torch.set_num_threads(1 if a.phase=='validate' else a.cores);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
for name in ['kda_next','kda_flow']:torch.ops.load_library(str(R/'.cache/torch_extensions'/name/(name+'.so')))
affinity=dict(cpus=cpus) if a.phase=='validate' else verify(a.cores,cpus)
x=torch.load(R/'reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt',weights_only=True)
rng=random.Random(202611110+a.rep);rows=[]
result=dict(complete=False,phase=a.phase,cores=a.cores,rep=a.rep,rows=rows,affinity=affinity,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),library_sha256=hashlib.sha256((R/'.cache/torch_extensions/kda_flow/kda_flow.so').read_bytes()).hexdigest(),scope='Exploratory controlled geometry replay using repeated trained4096 activation rows; fixed current common-repair baseline. Pilot selection and confirmation distinguished.')
out=O/f'{a.phase}_c{a.cores}_r{a.rep}.json';assert not out.exists()
def save():out.write_text(json.dumps(result,indent=2)+'\n')
def measure(calls,reset):
 if a.phase=='validate':return {}
 cal={};samples={n:[] for n in calls};usage={n:[] for n in calls};orders=[]
 for n,f in calls.items():
  z=[]
  for _ in range(3):reset();t=time.perf_counter_ns();f();z.append((time.perf_counter_ns()-t)/1e6)
  cal[n]=z
 count=max(1,min(256,math.ceil(40/max(statistics.median(z) for z in cal.values()))))
 windows=7 if a.phase=='pilot' else 9
 for _ in range(windows):
  order=list(calls);rng.shuffle(order);orders.append(order)
  for n in order:
   reset();u=resource.getrusage(resource.RUSAGE_SELF);t=time.perf_counter_ns()
   for _ in range(count):calls[n]()
   elapsed=(time.perf_counter_ns()-t)/1e6/count;v=resource.getrusage(resource.RUSAGE_SELF)
   samples[n].append(elapsed);usage[n].append(dict(minflt=(v.ru_minflt-u.ru_minflt)/count,cpu_ms=((v.ru_utime+v.ru_stime)-(u.ru_utime+u.ru_stime))*1000/count))
 return dict(count=count,orders=orders,calibration_ms=cal,variants={n:dict(median_ms=statistics.median(z),windows_ms=z,usage=usage[n]) for n,z in samples.items()})
cases=[('prefill_L326',[326]),('prefill_L1286',[1286]),('prefill_L6843',[6843]),('prefill_B4_equal',[1286]*4),('prefill_B4_ragged',[326,624,1286,2908])]
cases += [('decode_B'+str(b),[1]*b) for b in [1,4,8]]
if a.phase=='validate':cases=[('prefill_tail',[17,33,7,0]),('prefill_full',[64,128]),('decode_short',[1,3,16,0])]
for name,lengths in cases:
 T=sum(lengths);N=len(lengths);ix=torch.arange(T)%4096;q,k,v,g,b=[x[n][ix].contiguous() for n in ['q','k','v','g','beta']]
 torch.manual_seed(20261110);initial=torch.randn(N+2,32,128,128)*.01;pool=initial.clone();idx=torch.arange(N,dtype=torch.int32)
 if a.phase=='validate' and name=='prefill_tail':idx[2]=-1
 cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32)
 def reset():pool.copy_(initial)
 def baseline():return torch.ops.kda_flow.reference(q,k,v,g,b,pool,idx,cu,32,7,31)
 def previous():return torch.ops.kda_next.forward(q,k,v,g,b,pool,idx,cu,32,7,31)
 calls=dict(baseline_A=baseline,baseline_B=baseline)
 if name.startswith('prefill'):
  for W in ([1,8,32] if a.phase=='pilot' else [8,32]):
   for RV in [128,64]:calls[f'window{W}_rows{RV}']=lambda w=W,r=RV:torch.ops.kda_flow.prefill(q,k,v,g,b,pool,idx,cu,32,w,r)
  if a.phase=='validate':
   for C in [16,64]:
    for RV in [32,64,128]:calls[f'C{C}_row{RV}']=lambda c=C,r=RV:torch.ops.kda_flow.prefill(q,k,v,g,b,pool,idx,cu,c,8,r)
 else:
  for workers in ([1,8,16,32,64] if a.phase=='pilot' else [8,16,32,64]):
   for RV,style in [(128,0),(64,0),(64,1),(128,2)]:
    if a.phase=='validate':workers=1
    calls[f'workers{workers}_rows{RV}_style{style}']=lambda p=workers,r=RV,s=style:torch.ops.kda_flow.decode(q,k,v,g,b,pool,idx,cu,r,p,s)
 reset();prev=previous()[0].clone();prevstate=pool.clone();reset();ref=baseline()[0].clone();refstate=pool.clone()
 assert torch.equal(ref,prev) and torch.equal(refstate,prevstate),'common repairs must be bitwise'
 validation={}
 for n,f in calls.items():
  reset();o=f()[0];nrms=float((o.float()-ref.float()).square().mean().sqrt()/ref.float().square().mean().sqrt().clamp_min(1e-12));snrms=float((pool-refstate).square().mean().sqrt()/refstate.square().mean().sqrt().clamp_min(1e-12))
  same=torch.equal(o,ref) and torch.equal(pool,refstate)
  # C changes retain math but alter BF16 accumulation path; algebraic style2 also has output reassociation.
  required_bitwise=(not n.startswith('C')) and (not n.endswith('style2'))
  assert (same if required_bitwise else nrms<.02 and snrms<.02),(name,n,nrms,snrms)
  validation[n]=dict(bitwise=same,output_nrms=nrms,state_nrms=snrms)
 row=dict(case=name,lengths=lengths,heads=32,validation=validation,**measure(calls,reset));rows.append(row);save()
 print('FLOW CANDIDATE',name,'validated' if a.phase=='validate' else {n:round(z['median_ms'],5) for n,z in row['variants'].items()},flush=True)
 # Reference equivalence over continued-state trajectories and preserve prior output ownership.
 if a.phase=='validate':
  for n,f in calls.items():
   reset();outs=[f()[0].clone() for _ in range(32)];candidate_state=pool.clone();reset();refs=[baseline()[0].clone() for _ in range(32)]
   er=float((torch.stack(outs).float()-torch.stack(refs).float()).square().mean().sqrt()/torch.stack(refs).float().square().mean().sqrt().clamp_min(1e-12));se=float((candidate_state-pool).square().mean().sqrt()/pool.square().mean().sqrt().clamp_min(1e-12));assert er<.02 and se<.02,(name,n,er,se)
   reset();live=f()[0];saved=live.clone();f();assert torch.equal(live,saved),'output ownership'
  row['continued32_output_ownership']=True;save()
 del q,k,v,g,b,pool,initial,ref,refstate,prev,prevstate
result['complete']=True;result['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save();print('FLOW CANDIDATE COMPLETE',a.phase,flush=True)
