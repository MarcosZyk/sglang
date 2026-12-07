from pathlib import Path
import os,time,json,hashlib,datetime,fcntl,random,statistics,resource
assert Path('/.dockerenv').exists()
R=Path('/workspace');O=R/'reports/kda_system/causal_diagnosis_20261109/background_pause_control';P=O/'plan.json';plan=json.loads(P.read_text());ph=hashlib.sha256(P.read_bytes()).hexdigest()
for f,h in plan['hashes'].items():assert hashlib.sha256((R/f).read_bytes()).hexdigest()==h,f
status=dict(complete=False,pid=os.getpid(),ready=False,plan_sha256=ph,finished=[],rows=[])
def save():(O/'status.json').write_text(json.dumps(status,indent=2)+'\n')
save()
try:
 with (R/'reports/servegen_evaluation/.pipeline.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  from balanced_affinity_causal import configure,verify
  cpus=configure(64)
  import torch
  torch.set_num_threads(64);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
  for n in ['kda_system','kda_optimality','causal_thread_timing']:torch.ops.load_library(str(R/'.cache/torch_extensions'/n/(n+'.so')))
  status['affinity']=verify(64,cpus);cases=[]
  for L,name in [(1,'trained_text_layer0.pt'),(1024,'trained_text_layer0.pt'),(4096,'trained_text_layer0_t4096_b1.pt')]:
   x=torch.load(R/'reports/kimi_linear_e2e'/name,weights_only=True);q,k,v,g,beta=[x[n][:L] for n in ['q','k','v','g','beta']];initial=x['pool'].clone();idx=x['idx'];cu=torch.tensor([0,L],dtype=torch.int32);pool=initial.clone()
   args=(q,k,v,g,beta,pool,idx,cu,32,7)
   pool.copy_(initial);ref=torch.ops.kda_system.forward(*args)[0].clone();refstate=pool.clone()
   for flag in [0,7]:
    pool.copy_(initial);o,_,st=torch.ops.causal_thread_timing.forward(*args,flag,True);assert torch.equal(o,ref) and torch.equal(pool,refstate)
   pool.copy_(initial);o,_=torch.ops.kda_optimality.forward(*args,7);assert torch.equal(o,ref) and torch.equal(pool,refstate)
   cases.append(dict(length=L,args=args,pool=pool,initial=initial))
  status['ready']=True;save();rng=random.Random(plan['seed'])
  for seq,stage in enumerate(plan['stages']):
   deadline=time.monotonic()+180
   while True:
    try:ctl=json.loads((O/'control.json').read_text())
    except FileNotFoundError:ctl={}
    if ctl.get('seq')==seq:assert ctl['stage']==stage;break
    assert time.monotonic()<deadline,'controller deadline';time.sleep(.025)
   status['active']=dict(seq=seq,stage=stage);save()
   for x in cases:
    args=x['args'];pool=x['pool'];initial=x['initial'];L=x['length'];count=128 if L==1 else 1
    calls={'baseline_A':lambda:torch.ops.kda_system.forward(*args),'baseline_B':lambda:torch.ops.kda_system.forward(*args),'optimized':lambda:torch.ops.kda_optimality.forward(*args,7)}
    row=dict(seq=seq,stage=stage,length=L,count=count,windows=[],profiles=[])
    for win in range(7):
     order=list(calls);rng.shuffle(order);ms={};cpu_ms={};queue_ms={}
     for n in order:
      pool.copy_(initial);before=[int(v) for v in Path('/proc/thread-self/schedstat').read_text().split()];ct=time.thread_time_ns();t=time.perf_counter_ns()
      for _ in range(count):calls[n]()
      dt=time.perf_counter_ns()-t;dc=time.thread_time_ns()-ct;after=[int(v) for v in Path('/proc/thread-self/schedstat').read_text().split()]
      ms[n]=dt/1e6/count;cpu_ms[n]=dc/1e6/count;queue_ms[n]=(after[1]-before[1])/1e6/count
     row['windows'].append(dict(order=order,wall_ms=ms,caller_cpu_ms=cpu_ms,main_runqueue_ms=queue_ms))
     for flag in [0,7]:
      pool.copy_(initial);before=[int(v) for v in Path('/proc/thread-self/schedstat').read_text().split()];t=time.perf_counter_ns();o,_,st=torch.ops.causal_thread_timing.forward(*args,flag,True);dt=time.perf_counter_ns()-t;after=[int(v) for v in Path('/proc/thread-self/schedstat').read_text().split()];data=st.tolist()
      row['profiles'].append(dict(flags=flag,window=win,external_wall_ns=dt,main_runqueue_ns=after[1]-before[1],caller=data[0],callbacks=[v for v in data[1:] if v[15]]))
    row['medians']={n:dict(wall_ms=statistics.median(v['wall_ms'][n] for v in row['windows']),caller_cpu_ms=statistics.median(v['caller_cpu_ms'][n] for v in row['windows']),runqueue_ms=statistics.median(v['main_runqueue_ms'][n] for v in row['windows'])) for n in calls}
    status['rows'].append(row);save();print('PAUSE CONTROL',seq,stage,L,row['medians'],flush=True)
   status['finished'].append(seq);status['active']=None;save()
 status['complete']=True;status['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save();print('ABA PAUSE CONTROL COMPLETE',flush=True)
except BaseException as e:status['error']=repr(e);save();raise
