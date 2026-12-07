from pathlib import Path
import os,argparse,json,time,random,statistics,math,hashlib
assert Path('/.dockerenv').exists()
a=argparse.ArgumentParser();a.add_argument('--threads',type=int,default=16);a.add_argument('--rep',type=int,default=0);a.add_argument('--pilot',action='store_true');a.add_argument('--isa',default='default');args=a.parse_args()
os.sched_setaffinity(0,range(32,32+args.threads));os.environ['OMP_NUM_THREADS']=str(args.threads)
import torch
torch.set_num_threads(args.threads);torch.set_num_interop_threads(1);torch.set_grad_enabled(False);torch.ops.load_library('/workspace/.cache/torch_extensions/kda_system/kda_system.so');torch.ops.load_library('/workspace/.cache/torch_extensions/kda_cpu_poc/kda_cpu_poc.so')
r=Path('/workspace/reports/kda_system');plan=json.loads((r/'plan.json').read_text());rng=random.Random(17239+args.rep);rows=[]
def error(x,y):
 diff=x.float()-y.float();nr=float(diff.square().mean().sqrt()/y.float().square().mean().sqrt().clamp_min(1e-12));return {'finite':bool(x.isfinite().all()),'normalized_rms':nr,'close':bool(torch.allclose(x.float(),y.float(),atol=.005,rtol=.02)) and nr<=.02}
for case in plan['cases']:
 if args.pilot and case['split']!='design':continue
 torch.manual_seed(case['seed']);lengths=case['lengths'];T=sum(lengths);H=case['heads'];D=128;B=len(lengths);poolsize=case.get('pool',B+1)
 proj=torch.randn(T,H,3*D,dtype=torch.bfloat16);q,k,v=proj.split(D,-1);v.mul_(.1);g=-torch.rand(T,H,D)*(.05 if case['gate']=='weak' else 5.)
 if case['gate']=='mixed':g[:,:,:32]=-torch.rand(T,H,32)*1e-5
 beta=torch.rand(T,H);idx=torch.arange(B,dtype=torch.int32);cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32);initial=torch.randn(poolsize,H,D,D)*.02;pool=initial.clone();active=initial[:B].clone();alpha=g.exp();kn=torch.nn.functional.normalize(k.float(),dim=-1).contiguous();delta=torch.randn(T,H,D)*.05
 fns={}
 for var in plan['variants']:
  name=var['name'];mode=var['mode'];C=var['chunk'];kind=var['kind']
  if kind=='forward':fns[name]=lambda mode=mode,C=C:torch.ops.kda_system.forward(q,k,v,g,beta,pool,idx,cu,C,mode)
  elif kind=='update':fns[name]=lambda mode=mode,C=C:torch.ops.kda_system.update(kn,delta,alpha,pool,idx,cu,C,mode)
  elif kind=='oldpool':
   def oldpool(C=C):
    out,final=torch.ops.kda_poc.forward(q,k,v,g,beta,pool,idx,cu,C,0);pool.index_copy_(0,idx.long(),final.index_select(0,idx.long()));return out,pool
   fns[name]=oldpool
 def reset():pool[:B].copy_(active)
 reset();refout,refstate=torch.ops.kda_system.forward(q,k,v,g,beta,pool,idx,cu,32,2);refout=refout.clone();refstate=refstate.clone();reset();update_ref=torch.ops.kda_system.update(kn,delta,alpha,pool,idx,cu,32,1).clone();parity={}
 for var in plan['variants']:
  reset();result=fns[var['name']]()
  if var['kind']=='update':checks={'state':error(result[:B],update_ref[:B])}
  else:checks={'output':error(result[0],refout),'state':error(result[1][:B],refstate[:B])}
  parity[var['name']]=checks;assert all(x['finite'] and x['close'] for x in checks.values()),(case,var,checks)
 timings={name:[] for name in fns};orders=[]
 for name in fns:reset();fns[name]()
 for win in range(3 if args.pilot else 7):
  order=list(fns);rng.shuffle(order);orders.append(order)
  for name in order:
   # Inputs and selected recurrent state restored before every measured call.
   # Warmups run on identical inputs. Reset work is outside timing for every variant.
   reset();t=time.perf_counter_ns();fns[name]();dt=time.perf_counter_ns()-t;timings[name].append(dt/1e6)
 row={'case':case,'variants':{name:{'median_ms':statistics.median(vals),'windows_ms':vals} for name,vals in timings.items()},'parity':parity,'orders':orders};rows.append(row)
 result={'complete':False,'threads':args.threads,'rep':args.rep,'isa':args.isa,'rows':rows,'plan_sha256':hashlib.sha256((r/'plan.json').read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(Path('research/kda_system/kda_system.cpp').read_bytes()).hexdigest(),'affinity':sorted(os.sched_getaffinity(0))}
 path=r/(f'pilot_{args.isa}_t{args.threads}.json' if args.pilot else f'trial_{args.isa}_t{args.threads}_r{args.rep}.json');path.write_text(json.dumps(result,indent=2)+'\n')
 v=row['variants'];base=min(x['median_ms'] for n,x in v.items() if n.startswith(('cpu_','fp32_')));update_base=min(x['median_ms'] for n,x in v.items() if n.startswith('update_cpu'))
 print(json.dumps({'case':case,'core_speedup':base/v['policy']['median_ms'],'update_speedup':update_base/v['update_fused64']['median_ms'],'timings':{n:x['median_ms'] for n,x in v.items()}}),flush=True)
result['complete']=True;path.write_text(json.dumps(result,indent=2)+'\n')
