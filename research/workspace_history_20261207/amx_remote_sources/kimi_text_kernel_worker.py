"""Fresh-process complete KDA core timing on real trained-model text traces."""
from pathlib import Path
import argparse, os
assert Path('/.dockerenv').exists()
a=argparse.ArgumentParser();a.add_argument('--cores',type=int,required=True);a.add_argument('--rep',type=int,required=True);args=a.parse_args()
from balanced_affinity import configure,verify
cpus=configure(args.cores)
import hashlib,json,random,statistics,time,torch
torch.set_num_threads(args.cores);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
root=Path('/workspace');report=root/'reports/kimi_linear_e2e'
for name in ['kda_system','kda_optimality']:torch.ops.load_library(str(root/'.cache/torch_extensions'/name/(name+'.so')))
affinity=verify(args.cores,cpus);rows=[];rng=random.Random(3412+args.rep)
for path in sorted(report.glob('trained_text_layer0*.pt')):
 x=torch.load(path,weights_only=True);assert x['modality']=='text' and x['revision']=='e1df551a447157d4658b573f9a695d57658590e9'
 q,k,v,g,b=[x[z] for z in ['q','k','v','g','beta']];initial=x['pool'];pool=initial.clone();idx=x['idx'];cu=x['cu']
 def reset():pool.copy_(initial)
 def run(variant):
  if variant=='baseline':return torch.ops.kda_system.forward(q,k,v,g,b,pool,idx,cu,32,7)[0]
  return torch.ops.kda_optimality.forward(q,k,v,g,b,pool,idx,cu,32,7,7)[0]
 reset();reference=run('baseline').clone();reference_state=pool.clone()
 reset();actual=run('optimized');state=pool.clone()
 def err(a,b):return float((a.float()-b.float()).square().mean().sqrt()/b.float().square().mean().sqrt().clamp_min(1e-12))
 oe=err(actual,reference);se=err(state,reference_state)
 assert actual.isfinite().all() and state.isfinite().all() and oe<.02 and se<.02,(oe,se)
 # One validated warmup per variant above; nine randomized paired windows.
 reset();start=time.perf_counter_ns();run('baseline');probe=(time.perf_counter_ns()-start)/1e6
 repeats=max(1,min(16,int(50/max(probe,.001))));times={z:[] for z in ['baseline','optimized']};orders=[]
 for window in range(9):
  order=['baseline','optimized'];rng.shuffle(order);orders.append(order)
  for variant in order:
   calls=[]
   for _ in range(repeats):
    reset();start=time.perf_counter_ns();run(variant);calls.append((time.perf_counter_ns()-start)/1e6)
   times[variant].append(statistics.mean(calls))
 medians={name:statistics.median(values) for name,values in times.items()}
 row=dict(trace=str(path.relative_to(root)),trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
          total_tokens=q.shape[0],lengths=(cu[1:]-cu[:-1]).tolist(),heads=q.shape[1],batch=idx.numel(),
          output_nrms=oe,state_nrms=se,window_means_ms=times,median_ms=medians,
          speedup=medians['baseline']/medians['optimized'],orders=orders,calls_per_window=repeats)
 rows.append(row)
 print('TEXT CORE',args.cores,args.rep,row['lengths'],'old/new ms',medians,'speedup',round(row['speedup'],3),flush=True)
record=dict(complete=True,cores=args.cores,rep=args.rep,affinity=affinity,rows=rows,
 scope='Complete C32/mode7 KDA core replay of pure-text activations from full trained 48B SGLang requests. Baseline already uses AMX; no e2e-speedup claim. Canonical-state reset outside timer. Shared-host affinity, no core isolation.',
 ld_preload=os.environ.get('LD_PRELOAD'),worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(report/f'text_core_c{args.cores}_r{args.rep}.json').write_text(json.dumps(record,indent=2)+'\n')
