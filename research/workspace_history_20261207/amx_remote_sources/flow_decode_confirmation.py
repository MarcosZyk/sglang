"""Fixed decode policy, team-transition and 20-layer-state reuse controls."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,random,resource,statistics,time
assert Path('/.dockerenv').exists()
p=argparse.ArgumentParser();p.add_argument('--cores',type=int,default=64);p.add_argument('--rep',type=int,default=0);p.add_argument('--prefix',default='decode_confirm');a=p.parse_args()
R=Path('/workspace');O=R/'reports/kda_system/flow_exploration_20261110'
from balanced_affinity import configure,verify
cpus=configure(a.cores)
import torch
torch.set_num_threads(a.cores);torch.set_num_interop_threads(1);torch.set_grad_enabled(False);torch.ops.load_library(str(R/'.cache/torch_extensions/kda_flow/kda_flow.so'))
affinity=verify(a.cores,cpus);x=torch.load(R/'reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt',weights_only=True)
mapping={p:torch.ops.kda_flow.mapping(p).tolist() for p in [8,16,a.cores]}
for p,m in mapping.items():assert all(z[1]==1 and z[2]==p for z in m) and sorted(z[0] for z in m)==sorted(cpus[:p])
rng=random.Random(202611130+a.rep);rows=[]
record=dict(complete=False,cores=a.cores,rep=a.rep,rows=rows,affinity=affinity,mapping=mapping,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),library_sha256=hashlib.sha256((R/'.cache/torch_extensions/kda_flow/kda_flow.so').read_bytes()).hexdigest(),policy='style0/RV128;workers8 forB1/B4,workers16 forB8. Fixed from pilot_v2. Shared zeroed fresh output and focused scratch.',scope='Controlled complete decode operator. Trained QKV/gate rows; nonzero FP32 indexed states. warm single-layer versus20-layer round-robin. Full-team predecessor EACH call; core and core+full-team successor boundaries separately clocked, not differences of medians.')
out=O/f'{a.prefix}_c{a.cores}_r{a.rep}.json';assert not out.exists()
def save():out.write_text(json.dumps(record,indent=2)+'\n')
for B in [1,4,8]:
 q,k,v,g,b=[x[n][:B].contiguous() for n in ['q','k','v','g','beta']]
 idx=torch.arange(B,dtype=torch.int32);cu=torch.arange(B+1,dtype=torch.int32)
 selected=8 if B<=4 else 16
 for layers in [1,20]:
  torch.manual_seed(20261110);initial=torch.randn(layers,B+1,32,128,128)*.01;pool=initial.clone()
  calls={'baseline_A':lambda z:torch.ops.kda_flow.reference(q,k,v,g,b,z,idx,cu,32,7,31),'baseline_B':lambda z:torch.ops.kda_flow.reference(q,k,v,g,b,z,idx,cu,32,7,31),'full_team_control':lambda z:torch.ops.kda_flow.decode(q,k,v,g,b,z,idx,cu,128,a.cores,0),'selected':lambda z:torch.ops.kda_flow.decode(q,k,v,g,b,z,idx,cu,128,selected,0)}
  ref=None;rs=None
  for name,call in calls.items():
   pool.copy_(initial);outs=[call(pool[l])[0].clone() for l in range(layers)]
   if ref is None:ref=torch.stack(outs);rs=pool.clone()
   else:assert torch.equal(torch.stack(outs),ref) and torch.equal(pool,rs),(B,layers,name)
  for condition in ['warm','full_team_transition']:
   data={n:[] for n in calls};orders=[]
   count=120 if layers==1 else 40
   for win in range(7):
    order=list(calls);rng.shuffle(order);orders.append(order)
    for name in order:
     pool.copy_(initial);call=calls[name]
     for t in range(4):call(pool[t%layers])
     core=[];cycles=[];usage=resource.getrusage(resource.RUSAGE_SELF)
     for t in range(count):
      if condition=='full_team_transition':torch.ops.kda_flow.mapping(a.cores)
      begin=time.perf_counter_ns();call(pool[t%layers]);end=time.perf_counter_ns()
      if condition=='full_team_transition':
       torch.ops.kda_flow.mapping(a.cores);cycle_end=time.perf_counter_ns();cycles.append((cycle_end-begin)/1e6)
      core.append((end-begin)/1e6)
     after=resource.getrusage(resource.RUSAGE_SELF)
     data[name].append(dict(core_ms=statistics.median(core),cycle_ms=statistics.median(cycles) if cycles else None,all_core_ms=core,minflt=(after.ru_minflt-usage.ru_minflt)/count,cpu_ms=((after.ru_utime+after.ru_stime)-(usage.ru_utime+usage.ru_stime))*1000/count))
   row=dict(B=B,layers=layers,condition=condition,selected_workers=selected,count=count,orders=orders,bitwise=True,variants={n:dict(median_core_ms=statistics.median(z['core_ms'] for z in samples),median_cycle_ms=statistics.median(z['cycle_ms'] for z in samples) if condition!='warm' else None,windows=samples) for n,samples in data.items()})
   rows.append(row);save();print('DECODE CONFIRM',a.cores,a.rep,B,layers,condition,{n:round(z['median_core_ms'],5) for n,z in row['variants'].items()},'cycles',{n:None if z['median_cycle_ms'] is None else round(z['median_cycle_ms'],5) for n,z in row['variants'].items()},flush=True)
  del pool,initial,ref,rs
 del q,k,v,g,b
record['complete']=True;record['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save();print('DECODE CONFIRM COMPLETE',flush=True)
