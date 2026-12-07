"""Observer-controlled dispatch profile and independent actual-KDA TID trace."""
from pathlib import Path
import datetime,hashlib,json,os,random,statistics,time
assert Path('/.dockerenv').exists()
R=Path('/workspace');O=R/'reports/kda_system/flow_exploration_20261110'
out=O/'executor_profile_v2.json';assert not out.exists()
from balanced_affinity import configure,verify
cpus=configure(64)
import torch
torch.set_num_threads(64);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
for name in ['kda_executor_probe','kda_flow']:torch.ops.load_library(str(R/'.cache/torch_extensions'/name/(name+'.so')))
affinity=verify(64,cpus)
data=torch.ones(1<<20)
def trigger():torch.add(data,1.,out=data)
for _ in range(8):trigger()
mappings={w:torch.ops.kda_executor_probe.prepare_pool(w).tolist() for w in [8,16,32,64]}
rows=[];record=dict(complete=False,affinity=affinity,rows=rows,private_pool_mapping=mappings,
 primary_sha256=hashlib.sha256((R/'.cache/torch_extensions/kda_flow/kda_flow.so').read_bytes()).hexdigest(),
 source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 scope='Diagnostic marker microbenchmark with matched profiled/unprofiled observers. Per-task tracing overhead retained, not KDA latency. Independent actual-primary-KDA full-team TID trace is outside timed loops.')
def save():out.write_text(json.dumps(record,indent=2)+'\n')
rng=random.Random(202611242)
for workers,tasks in [(8,32),(32,32),(64,32),(16,128),(32,256)]:
 variants={};orders=[]
 reference=None
 for kind in range(4):
  trigger();stats,markers=torch.ops.kda_executor_probe.executor_profile(workers,tasks,kind)
  if reference is None:reference=markers.clone()
  else:assert torch.equal(reference,markers)
  assert stats[0,10].item()==0, 'No fallback cold setup in diagnostic timing'
  assert stats[0,13]==stats[0,14] and stats[0,15]==stats[0,16] and stats[0,17]==stats[0,18]==64
 samples={k:[] for k in range(4)}
 for window in range(7):
  kinds=list(range(4));rng.shuffle(kinds);orders.append(kinds)
  for kind in kinds:
   walls=[];cycles=[];dispatch=[];last=None
   for j in range(12):
    trigger();begin=time.perf_counter_ns();stats,markers=torch.ops.kda_executor_probe.executor_profile(workers,tasks,kind);end=time.perf_counter_ns();trigger();stop=time.perf_counter_ns()
    walls.append((end-begin)/1e6);cycles.append((stop-begin)/1e6);dispatch.append(stats[0,0].item()/1e6);last=stats.tolist()
   assert torch.equal(markers,reference)
   samples[kind].append(dict(wall_ms=statistics.median(walls),cycle_ms=statistics.median(cycles),dispatch_ms=statistics.median(dispatch),last_profile=last,raw_wall_ms=walls,raw_cycle_ms=cycles))
 for kind,ws in samples.items():
  variants[str(kind)]=dict(median_wall_ms=statistics.median(w['wall_ms'] for w in ws),
   median_cycle_ms=statistics.median(w['cycle_ms'] for w in ws),
   median_dispatch_ms=statistics.median(w['dispatch_ms'] for w in ws),windows=ws)
 row=dict(workers=workers,tasks=tasks,bitwise_markers=True,orders=orders,variants=variants)
 rows.append(row);save();print('EXECUTOR PROFILE',workers,tasks,{k:round(z['median_dispatch_ms'],5) for k,z in variants.items()},'cycles',{k:round(z['median_cycle_ms'],5) for k,z in variants.items()},flush=True)
# Actual KDA trace: keep it separate from marker/profile timing and from primary timings.
x=torch.load(R/'reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt',weights_only=True)
primary_mappings={w:torch.ops.kda_flow.mapping_pool(w).tolist() for w in [8,16]}
traces=[]
for B,workers in [(1,8),(4,16),(8,None)]:
 q,k,v,g,b=[x[n][:B].contiguous() for n in ['q','k','v','g','beta']]
 pool=torch.zeros(B+1,32,128,128);idx=torch.arange(B,dtype=torch.int32);cu=torch.arange(B+1,dtype=torch.int32)
 trigger();before_mapping=torch.ops.kda_executor_probe.omp_mapping(64).tolist();before=torch.ops.kda_executor_probe.task_ids().tolist()
 if workers is None:torch.ops.kda_flow.reference(q,k,v,g,b,pool,idx,cu,32,7,31)
 else:torch.ops.kda_flow.decode_pool(q,k,v,g,b,pool,idx,cu,128,workers,0)
 after=torch.ops.kda_executor_probe.task_ids().tolist();trigger();successor=torch.ops.kda_executor_probe.task_ids().tolist();after_mapping=torch.ops.kda_executor_probe.omp_mapping(64).tolist()
 team_before={r[1] for r in before_mapping};team_after={r[1] for r in after_mapping}
 assert team_before<=set(after) and team_before<=set(successor) and team_before==team_after
 traces.append(dict(B=B,workers=workers,task_ids_before=before,task_ids_after_kda=after,task_ids_after_successor=successor,
  omp_mapping_before=before_mapping,omp_mapping_after=after_mapping,team_tids_preserved=True,team_mapping_preserved=before_mapping==after_mapping))
 print('ACTUAL KDA TEAM TRACE',B,'all64teamTIDs preserved',flush=True)
record.update(complete=True,actual_kda_traces=traces,primary_pool_mapping=primary_mappings,finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
save();print('EXECUTOR PROFILE COMPLETE',flush=True)
