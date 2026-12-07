from pathlib import Path
import argparse,os,json,hashlib,datetime,time,random,resource,statistics
assert Path('/.dockerenv').exists()
p=argparse.ArgumentParser();p.add_argument('--cores',type=int,required=True);p.add_argument('--rep',type=int,required=True);p.add_argument('--validate',action='store_true');a=p.parse_args()
R=Path('/workspace');O=R/'reports/kda_system/clean_diagnosis_20261109/thread_retry_ldclean';P=O/'plan.json';plan=json.loads(P.read_text());ph=hashlib.sha256(P.read_bytes()).hexdigest()
for f,h in plan['hashes'].items():assert hashlib.sha256((R/f).read_bytes()).hexdigest()==h,f
if a.validate:cpus=sorted(os.sched_getaffinity(0));assert a.cores==1 and len(cpus)==1
else:
 from balanced_affinity_causal import configure,verify
 cpus=configure(a.cores)
import torch
torch.set_num_threads(a.cores);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
for n in ['kda_system','kda_optimality','causal_thread_timing']:torch.ops.load_library(str(R/'.cache/torch_extensions'/n/(n+'.so')))
affinity={'cpus':cpus} if a.validate else verify(a.cores,cpus)
rows=[];path=O/('validation.json' if a.validate else f'c{a.cores}_r{a.rep}.json');assert not path.exists()
record=dict(complete=False,cores=a.cores,rep=a.rep,affinity=affinity,plan_sha256=ph,rows=rows,LD_PRELOAD=os.environ.get('LD_PRELOAD'),openmp_libraries=sorted(set(x.split()[-1] for x in Path('/proc/self/maps').read_text().splitlines() if any(k in x for k in ['libiomp','libgomp','libomp.']))))
def save():path.write_text(json.dumps(record,indent=2)+'\n')
rng=random.Random(plan['seed']+a.rep)
def sched():return [int(x) for x in Path('/proc/thread-self/schedstat').read_text().split()]
for length,trace in [(1024,'trained_text_layer0.pt'),(4096,'trained_text_layer0_t4096_b1.pt')]:
 x=torch.load(R/'reports/kimi_linear_e2e'/trace,weights_only=True);q,k,v,g,beta=[x[n][:length] for n in ['q','k','v','g','beta']];initial=x['pool'].clone();idx=x['idx'];cu=torch.tensor([0,length],dtype=torch.int32);pool=initial.clone()
 def reset():pool.copy_(initial)
 def base():return torch.ops.kda_system.forward(q,k,v,g,beta,pool,idx,cu,32,7)
 def probe(flags,enabled):return torch.ops.causal_thread_timing.forward(q,k,v,g,beta,pool,idx,cu,32,7,flags,enabled)
 reset();ref=base()[0].clone();refpool=pool.clone()
 for flags in [0,7]:
  for enabled in [False,True]:
   reset();z=probe(flags,enabled);assert torch.equal(z[0],ref) and torch.equal(pool,refpool)
   if enabled:
    active=z[2][1:][z[2][1:,15]>0];assert len(active)>0 and (active[:,16]>0).all() and torch.isfinite(active).all()
 row=dict(length=length,bitwise=True,observer_windows=[],profiles=[]);rows.append(row);save()
 if a.validate:continue
 calls={'original_A':base,'original_B':base,'probe_off':lambda:probe(0,False),'probe_on':lambda:probe(0,True)}
 for _ in range(5):
  order=list(calls);rng.shuffle(order);times={}
  for name in order:
   reset();t=time.perf_counter_ns();calls[name]();times[name]=(time.perf_counter_ns()-t)/1e6
  row['observer_windows'].append(dict(order=order,ms=times));save()
 for rep in range(plan['profile_pairs']):
  flags_order=[0,7];rng.shuffle(flags_order)
  for flags in flags_order:
   reset();before=sched();u0=resource.getrusage(resource.RUSAGE_SELF);t=time.perf_counter_ns();out,_,st=probe(flags,True);wall=time.perf_counter_ns()-t;u1=resource.getrusage(resource.RUSAGE_SELF);after=sched()
   data=st.tolist();active=[z for z in data[1:] if z[15]];assert active
   for z in active:assert sum(z[2:10])<=z[0]+2000 and z[16]>=0
   row['profiles'].append(dict(pair=rep,flags=flags,external_wall_ns=wall,process_cpu_ns=((u1.ru_utime+u1.ru_stime)-(u0.ru_utime+u0.ru_stime))*1e9,main_schedstat_delta=[b-a for a,b in zip(before,after)],caller=data[0],callbacks=active));save()
 print('THREAD CLOCK',a.cores,a.rep,length,len(row['profiles']),flush=True)
record['complete']=True;record['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save();print('THREAD PROBE COMPLETE',a.cores,a.rep,flush=True)
