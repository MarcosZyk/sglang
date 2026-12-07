"""Prespecified posthoc investigation of 96-core scaling; never alters primary runs."""
from pathlib import Path
import argparse,os
assert Path('/.dockerenv').exists()
from balanced_affinity import configure,verify
p=argparse.ArgumentParser();p.add_argument('--cores',type=int,required=True);p.add_argument('--rep',type=int,required=True);p.add_argument('--isa',choices=['default','avx512'],required=True);p.add_argument('--output',required=True);a=p.parse_args();cpus=configure(a.cores)
import hashlib,json,random,statistics,time,torch
root=Path('/workspace');r=root/'reports/kda_system';torch.set_num_threads(a.cores);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
for module in ['kda_system','kda_scale_diag']:
 torch.ops.load_library(str(root/'.cache/torch_extensions'/module/(module+'.so')))
affinity=verify(a.cores,cpus)
manifest=json.loads((r/'native_traces.json').read_text());out=[];rng=random.Random(410791+a.rep)
phase_names=['zero_fill','weighted_scan','delta_pack','state_decay','product_helper','state_layout','brgemm_release','task_wall']
worker_names=['scratch_allocation_ns','callback_wall_ns','task_count','callback_count','cpu']
def error(x,y):
 d=x.float()-y.float();return {'finite':bool(x.isfinite().all()),'normalized_rms':float(d.square().mean().sqrt()/y.float().square().mean().sqrt().clamp_min(1e-12))}
for case in ['large_observation','four_requests']:
 rec=next(z for z in manifest['rows'] if z['name']==case);path=root/rec['trace_path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==rec['trace_sha256'];full=torch.load(path,weights_only=True)
 for H in [24,96]:
  x={k:full[k][:,:H].contiguous() for k in ['normalized_k','delta','alpha']};expected=full['oracle_state'][:,:H].contiguous();idx=full['indices'];cu=full['cu'];B=len(idx);pool=torch.zeros(B+1,H,128,128)
  variants=[(f'direct{C}',C,0) for C in [16,32,64]]+[(f'materialized{C}',C,3) for C in [16,32,64]]
  if a.isa=='default':variants += [(f'fp32_{C}',C,1) for C in [16,32,64]]+[('simd',64,2)]
  checks={};times={name:[] for name,_,_ in variants};orders=[]
  for name,C,mode in variants:
   for _ in range(3):
    pool.zero_();torch.ops.kda_system.update(x['normalized_k'],x['delta'],x['alpha'],pool,idx,cu,C,mode)
   e=error(pool[:B],expected);assert e['finite'] and e['normalized_rms']<.02 and bool(pool[B:].count_nonzero()==0),(case,H,name,e);checks[name]=e
  for win in range(15):
   order=variants.copy();rng.shuffle(order);orders.append([z[0] for z in order])
   for name,C,mode in order:
    pool.zero_();begin=time.perf_counter_ns();torch.ops.kda_system.update(x['normalized_k'],x['delta'],x['alpha'],pool,idx,cu,C,mode);times[name].append((time.perf_counter_ns()-begin)/1e6)
  profiles={}
  for name,mode in [('direct64',0),('materialized64',3)]:
   windows=[]
   for win in range(10):
    pool.zero_();begin=time.perf_counter_ns();state,metrics,workers=torch.ops.kda_scale_diag.measure(x['normalized_k'],x['delta'],x['alpha'],pool,idx,cu,64,mode);wall=(time.perf_counter_ns()-begin)/1e6
    e=error(state[:B],expected);assert e['finite'] and e['normalized_rms']<.02
    active=workers[:,2]>0;task_counts=workers[active,2].to(torch.int64).tolist();assert sum(task_counts)==B*H
    summed=metrics.sum(0).tolist();assert all(v>=0 for v in summed) and summed[7]>=sum(summed[:7])
    record={'instrumented_wall_ms':wall,'summed_task_ns':dict(zip(phase_names,summed)),
      'worker_rows':[{key:float(v) for key,v in zip(worker_names,row)} for row in workers[active].tolist()],
      'active_callbacks':int(active.sum()),'task_counts':task_counts,'numerical':e}
    if win>=3:windows.append(record)
   profiles[name]={'chunk':64,'mode':mode,'windows':windows}
  out.append({'case':case,'heads':H,'lengths':rec['lengths'],'batch':B,'trace_sha256':rec['trace_sha256'],'plain_variants':{name:{'median_ms':statistics.median(v),'windows_ms':v} for name,v in times.items()},'orders':orders,'checks':checks,'profiles':profiles})
  print('SCALING DIAGNOSTIC',a.cores,a.rep,a.isa,case,H,{k:round(statistics.median(v),4) for k,v in times.items()},flush=True)
result={'complete':True,'classification':'Posthoc 96-core investigation, separate from primary speedup evidence','cores':a.cores,'rep':a.rep,'isa':a.isa,'affinity':affinity,'ld_preload':os.environ.get('LD_PRELOAD',''),'rows':out,
 'worker_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'published_kernel_sha256':hashlib.sha256((root/'research/kda_system/kda_system.cpp').read_bytes()).hexdigest(),
 'instrumented_kernel_sha256':hashlib.sha256((root/'research/kda_system/kda_scaling_diagnostic.cpp').read_bytes()).hexdigest(),
 'scope':'Plain timings: 3 warmups, 15 randomized windows, identical zero reset outside every call. Profiles: 3 warmups + 7 observed windows, elapsed work summed over tasks, scratch allocation and callback task counts. Profile timings include clock/metrics overhead and are not baseline speedups.'}
Path(a.output).write_text(json.dumps(result,indent=2)+'\n')
