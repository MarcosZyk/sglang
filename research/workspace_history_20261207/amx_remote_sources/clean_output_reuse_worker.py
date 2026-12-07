from pathlib import Path
import argparse,os,json,hashlib,time,statistics,random,resource,math,datetime
assert Path('/.dockerenv').exists()
p=argparse.ArgumentParser();p.add_argument('--cores',type=int,required=True);p.add_argument('--rep',type=int,required=True);p.add_argument('--validate',action='store_true');a=p.parse_args()
R=Path('/workspace');O=R/'reports/kda_system/clean_diagnosis_20261109/output_reuse';P=O/'plan.json';plan=json.loads(P.read_text());ph=hashlib.sha256(P.read_bytes()).hexdigest()
for f,h in plan['hashes'].items():assert hashlib.sha256((R/f).read_bytes()).hexdigest()==h
if a.validate:cpus=sorted(os.sched_getaffinity(0));assert a.cores==1 and len(cpus)==1
else:
 from balanced_affinity_causal import configure,verify
 cpus=configure(a.cores)
os.environ.pop('OMP_WAIT_POLICY',None)
import torch
torch.set_num_threads(a.cores);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
for n in ['kda_system','clean_output_reuse']:torch.ops.load_library(str(R/'.cache/torch_extensions'/n/(n+'.so')))
affinity={'cpus':cpus} if a.validate else verify(a.cores,cpus)
path=O/('validation.json' if a.validate else f'c{a.cores}_r{a.rep}.json');assert not path.exists();rows=[];rec=dict(complete=False,cores=a.cores,rep=a.rep,wait='default',affinity=affinity,LD_PRELOAD=os.environ.get('LD_PRELOAD'),rows=rows,plan_sha256=ph)
def save():
 t=path.with_suffix('.tmp');t.write_text(json.dumps(rec,indent=2)+'\n');t.replace(path)
def sched():return [int(x) for x in Path('/proc/thread-self/schedstat').read_text().split()]
rng=random.Random(plan['seed']+a.rep)
for case in plan['cases']:
 lengths=case['lengths'];T=sum(lengths);B=len(lengths);H=32
 x=torch.load(R/'reports/kimi_linear_e2e'/('trained_text_layer0_t4096_b1.pt' if T>1024 else 'trained_text_layer0.pt'),weights_only=True)
 q,k,v,g,beta=[x[n][:T].contiguous() for n in ['q','k','v','g','beta']]
 initial=x['pool'][x['idx'][0].item():x['idx'][0].item()+1].repeat(B,1,1,1);pool=initial.clone();idx=torch.arange(B,dtype=torch.int32)
 if case.get('invalid_last'):idx[-1]=-1
 cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32)
 allocation_start=time.perf_counter_ns();output_buffer=torch.empty_like(q);output_buffer.zero_();setup_ms=(time.perf_counter_ns()-allocation_start)/1e6
 def reset():pool.copy_(initial)
 def base():return torch.ops.kda_system.forward(q,k,v,g,beta,pool,idx,cu,32,7)
 def cand(z):return torch.ops.clean_output_reuse.forward(q,k,v,g,beta,pool,idx,cu,32,7,z,output_buffer)
 calls={'original_A':base,'original_B':base,'source_zero_A':lambda:cand(0),'source_zero_B':lambda:cand(0),'producer_writes':lambda:cand(1),'caller_output':lambda:cand(4)}
 reset();ref=base()[0].clone();refstate=pool.clone()
 for name,call in calls.items():
  reset();out=call()[0];assert torch.equal(out,ref) and torch.equal(pool,refstate),(case,name)
  out2=call()[0].clone();st2=pool.clone();reset();base();ref2=base()[0];assert torch.equal(out2,ref2) and torch.equal(pool,st2),(case,name,'continued')
 row=dict(case=case['name'],lengths=lengths,heads=H,invalid_last=case.get('invalid_last',False),bitwise_fresh_and_continued=True,output_buffer_setup_ms=setup_ms,output_buffer_bytes=output_buffer.numel()*output_buffer.element_size(),windows=[]);rows.append(row);save()
 if a.validate:continue
 cal=[]
 for name,call in calls.items():
  for _ in range(4):reset();t=time.perf_counter_ns();call();cal.append((time.perf_counter_ns()-t)/1e6)
 count=max(1,min(128,math.ceil(plan['window_ms']/statistics.median(cal))));row['count']=count
 for window in range(plan['windows']):
  order=list(calls);rng.shuffle(order);w=dict(window=window,order=order,variants={})
  for name in order:
   reset();s0=sched();u0=resource.getrusage(resource.RUSAGE_SELF);t=time.perf_counter_ns()
   for _ in range(count):calls[name]()
   wall=time.perf_counter_ns()-t;u1=resource.getrusage(resource.RUSAGE_SELF);s1=sched()
   w['variants'][name]=dict(wall_ms=wall/1e6/count,cpu_ms=((u1.ru_utime+u1.ru_stime)-(u0.ru_utime+u0.ru_stime))*1000/count,main_runqueue_ms=(s1[1]-s0[1])/1e6/count,minor_faults=(u1.ru_minflt-u0.ru_minflt)/count,major_faults=(u1.ru_majflt-u0.ru_majflt)/count,voluntary=(u1.ru_nvcsw-u0.ru_nvcsw)/count,involuntary=(u1.ru_nivcsw-u0.ru_nivcsw)/count)
  row['windows'].append(w);save()
 print('OUTPUT INIT',a.cores,a.rep,case['name'],{n:round(statistics.median(w['variants'][n]['wall_ms'] for w in row['windows']),5) for n in calls},flush=True)
rec['complete']=True;rec['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
