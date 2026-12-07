from pathlib import Path
import os,json,argparse,time,statistics,random,hashlib
assert Path('/.dockerenv').exists()
a=argparse.ArgumentParser();a.add_argument('--threads',type=int,required=True);a.add_argument('--rep',type=int,required=True);a.add_argument('--isa',default='default');a.add_argument('--only',default=None);args=a.parse_args();os.sched_setaffinity(0,range(32,32+args.threads));os.environ['OMP_NUM_THREADS']=str(args.threads)
import torch
torch.set_num_threads(args.threads);torch.set_num_interop_threads(1);torch.set_grad_enabled(False);torch.ops.load_library('/workspace/.cache/torch_extensions/kda_system/kda_system.so');r=Path('/workspace/reports/kda_system');traces=json.loads((r/'native_traces.json').read_text());rows=[];variants=[('cpu_simd','forward',2,32),('cpu_k3_portable','forward',6,32),('policy','forward',7,32)]+[(f'fp32_{c}','forward',1,c) for c in [16,32,64]]+[(f'materialized_amx_{c}','forward',0,c) for c in [16,32,64]]+[(f'canonical_{c}','forward',8,c) for c in [16,32,64]]+[(f'update_fused{c}','update',0,c) for c in [16,32,64]]+[(f'update_cpu_fp32{c}','update',1,c) for c in [16,32,64]]+[(f'update_cpu_simd{c}','update',2,c) for c in [16,32,64]]+[(f'update_transpose{c}','update',3,c) for c in [16,32,64]]
variants += [(f'dense_fp32_{c}','forward',5,c) for c in [16,32,64]]+[(f'dense_amx_{c}','forward',4,c) for c in [16,32,64]]
def error(x,y):
 d=x.float()-y.float();return {'normalized_rms':float(d.square().mean().sqrt()/y.float().square().mean().sqrt().clamp_min(1e-12)),'finite':bool(x.isfinite().all())}
for case in traces['rows']:
 if args.only and case['name']!=args.only:continue
 p=Path('/workspace')/case['trace_path'];assert hashlib.sha256(p.read_bytes()).hexdigest()==case['trace_sha256'];x=torch.load(p,weights_only=True);B=len(case['lengths']);H=96;pool=torch.zeros(B+1,H,128,128);idx=x['indices'];cu=x['cu'];fns={}
 for name,kind,mode,C in variants:
  if kind=='forward':fns[name]=lambda mode=mode,C=C:torch.ops.kda_system.forward(x['q'],x['k'],x['v'],x['g'],x['beta'],pool,idx,cu,C,mode)
  else:fns[name]=lambda mode=mode,C=C:torch.ops.kda_system.update(x['normalized_k'],x['delta'],x['alpha'],pool,idx,cu,C,mode)
 parity={};times={n:[] for n in fns};rng=random.Random(78429+args.rep);orders=[]
 for name,kind,mode,C in variants:
  pool.zero_();z=fns[name]();checks={'state':error((z[1] if kind=='forward' else z)[:B],x['oracle_state'])}
  if kind=='forward':checks['output']=error(z[0],x['oracle_output'])
  assert all(v['finite'] and v['normalized_rms']<.02 for v in checks.values()),(case['name'],name,checks);assert torch.count_nonzero(pool[B:])==0;parity[name]=checks
 for win in range(7):
  order=list(fns);rng.shuffle(order);orders.append(order)
  for name in order:
   pool.zero_();start=time.perf_counter_ns();fns[name]();times[name].append((time.perf_counter_ns()-start)/1e6)
 row={'case':{k:case[k] for k in ['name','sizes','image_tokens','lengths','trace_sha256']},'variants':{n:{'median_ms':statistics.median(v),'windows_ms':v} for n,v in times.items()},'parity':parity,'orders':orders};rows.append(row)
 result={'complete':False,'threads':args.threads,'rep':args.rep,'isa':args.isa,'rows':rows,'source_sha256':hashlib.sha256(Path('research/kda_system/kda_system.cpp').read_bytes()).hexdigest(),'scope':traces['scope']};out=r/f'native_{args.isa}_t{args.threads}_r{args.rep}.json';out.write_text(json.dumps(result,indent=2)+'\n');print(case['name'],{n:statistics.median(v) for n,v in times.items()},flush=True)
result['complete']=True;out.write_text(json.dumps(result,indent=2)+'\n')
