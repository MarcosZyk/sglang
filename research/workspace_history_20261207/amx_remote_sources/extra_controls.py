"""Additional C16 CPU controls; candidate/policy and held-out seeds unchanged."""
from pathlib import Path
import argparse,os,json,time,random,statistics,hashlib
assert Path('/.dockerenv').exists()
a=argparse.ArgumentParser();a.add_argument('--threads',type=int,required=True);a.add_argument('--rep',type=int,required=True);a.add_argument('--isa',required=True);args=a.parse_args();os.sched_setaffinity(0,range(32,32+args.threads));os.environ['OMP_NUM_THREADS']=str(args.threads)
import torch
torch.set_num_threads(args.threads);torch.set_num_interop_threads(1);torch.set_grad_enabled(False);torch.ops.load_library('/workspace/.cache/torch_extensions/kda_system/kda_system.so');r=Path('/workspace/reports/kda_system');plan=json.loads((r/'plan.json').read_text());rows=[]
for case in plan['cases']:
 torch.manual_seed(case['seed']);lengths=case['lengths'];T=sum(lengths);H=case['heads'];D=128;B=len(lengths);poolsize=case.get('pool',B+1);proj=torch.randn(T,H,3*D,dtype=torch.bfloat16);q,k,v=proj.split(D,-1);v.mul_(.1);g=-torch.rand(T,H,D)*(.05 if case['gate']=='weak' else 5.)
 if case['gate']=='mixed':g[:,:,:32]=-torch.rand(T,H,32)*1e-5
 beta=torch.rand(T,H);idx=torch.arange(B,dtype=torch.int32);cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32);initial=torch.randn(poolsize,H,D,D)*.02;pool=initial.clone();active=initial[:B].clone();alpha=g.exp();kn=torch.nn.functional.normalize(k.float(),dim=-1).contiguous();delta=torch.randn(T,H,D)*.05
 variants=[('update_cpu_fp3216',1,16),('update_cpu_simd16',2,16)]+([('update_fused16',0,16),('update_transpose16',3,16)] if args.isa=='avx512' else [])+[(f'dense_fp32_{c}',5,c) for c in [16,32,64]]+[(f'dense_amx_{c}',4,c) for c in [16,32,64]];times={name:[] for name,_,_ in variants};parity={};pool[:B].copy_(active);reference=torch.ops.kda_system.update(kn,delta,alpha,pool,idx,cu,32,1)[:B].clone();rng=random.Random(4828+args.rep);pool[:B].copy_(active);refout,refpool=torch.ops.kda_system.forward(q,k,v,g,beta,pool,idx,cu,32,2);refout=refout.clone();refpool=refpool[:B].clone()
 def call(name,mode,C):
  return torch.ops.kda_system.forward(q,k,v,g,beta,pool,idx,cu,C,mode) if name.startswith('dense_') else torch.ops.kda_system.update(kn,delta,alpha,pool,idx,cu,C,mode)
 for name,mode,C in variants:
  pool[:B].copy_(active);result=call(name,mode,C);z=result[1][:B] if name.startswith('dense_') else result[:B];target=refpool if name.startswith('dense_') else reference;d=z-target;nr=float(d.square().mean().sqrt()/target.square().mean().sqrt().clamp_min(1e-12));assert z.isfinite().all() and nr<.02;parity[name]={'state_nrms':nr}
  if name.startswith('dense_'):
   d=result[0].float()-refout.float();nr=float(d.square().mean().sqrt()/refout.float().square().mean().sqrt().clamp_min(1e-12));assert result[0].isfinite().all() and nr<.02;parity[name]['output_nrms']=nr
 for win in range(7):
  order=list(variants);rng.shuffle(order)
  for name,mode,C in order:
   pool[:B].copy_(active);start=time.perf_counter_ns();call(name,mode,C);times[name].append((time.perf_counter_ns()-start)/1e6)
 rows.append({'case':case,'variants':{n:{'median_ms':statistics.median(v),'windows_ms':v} for n,v in times.items()},'parity':parity})
result={'complete':True,'threads':args.threads,'rep':args.rep,'isa':args.isa,'rows':rows,'plan_sha256':hashlib.sha256((r/'plan.json').read_bytes()).hexdigest(),'scope':'Additional outgoing C16 and matrix-coefficient controls; identical seed/generation/state reset to frozen primary trial'};(r/f'controls16_{args.isa}_t{args.threads}_r{args.rep}.json').write_text(json.dumps(result,indent=2)+'\n')
