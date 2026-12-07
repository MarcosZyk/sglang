"""Balanced-core, local-head KDA sweep, using immutable trained image traces."""
from pathlib import Path
import argparse, os
from balanced_affinity import configure,verify
p=argparse.ArgumentParser();p.add_argument('--cores',type=int,required=True);p.add_argument('--rep',type=int,required=True);p.add_argument('--isa',choices=['default','avx512'],required=True);p.add_argument('--output',required=True);p.add_argument('--pilot',action='store_true');args=p.parse_args();cpus=configure(args.cores)
import hashlib,json,math,random,statistics,time,torch
root=Path('/workspace');r=root/'reports/kda_system';torch.set_num_threads(args.cores);torch.set_num_interop_threads(1);torch.set_grad_enabled(False);torch.ops.load_library(str(root/'.cache/torch_extensions/kda_system/kda_system.so'));affinity=verify(args.cores,cpus)
def error(a,b):
 d=a.float()-b.float();return {'finite':bool(a.isfinite().all()),'normalized_rms':float(d.square().mean().sqrt()/b.float().square().mean().sqrt().clamp_min(1e-12))}
manifest=json.loads((r/'native_traces.json').read_text());cases=[]
for rec in manifest['rows']:
 if args.pilot and rec['name']!='chat_square':continue
 path=root/rec['trace_path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==rec['trace_sha256'];x=torch.load(path,weights_only=True)
 cases.append({'name':rec['name'],'x':x,'initial':torch.zeros(len(x['indices']),96,128,128),'lengths':rec['lengths'],'sizes':rec['sizes'],'trace_sha256':rec['trace_sha256'],'scope':'Trained image-only layer-0 attention activation; local contiguous head subset.'})
if not args.pilot:
 base=cases[0];x={}
 for k in ['q','k','v','g','beta','normalized_k','alpha']:
  t=base['x'][k][-1:];x[k]=t.repeat((4,)+(1,)*(t.ndim-1)).contiguous()
 x['cu']=torch.arange(5,dtype=torch.int32);x['indices']=torch.arange(4,dtype=torch.int32);initial=base['x']['oracle_state'].repeat(4,1,1,1).contiguous()
 q=x['q'].double();k=x['k'].double();q=q/(q.square().sum(-1,keepdim=True)+1e-6).sqrt()/math.sqrt(128);k=k/(k.square().sum(-1,keepdim=True)+1e-6).sqrt();s=initial.double()*x['alpha'].double()[:,:,None,:];delta=x['beta'].double()[:,:,None]*(x['v'].double()-torch.einsum('bhvk,bhk->bhv',s,k));s+=delta[:,:,:,None]*k[:,:,None,:]
 x['delta']=delta.float();x['oracle_state']=s.float();x['oracle_output']=torch.einsum('bhvk,bhk->bhv',s,q).float()
 cases.append({'name':'replayed_decode_b4','x':x,'initial':initial,'lengths':[1]*4,'sizes':[],'trace_sha256':base['trace_sha256'],'scope':'Predetermined one-token replay after retained image state; no generated outputs.'})
variants=[]
for c in [16,32,64]:
 variants += [(f'direct{c}','update',0,c),(f'materialized{c}','update',3,c)]
 if args.isa=='default':variants += [(f'fp32_{c}','update',1,c)]
if args.isa=='default':variants += [('simd','update',2,64)]
variants += [('core_policy','forward',7,32),('core_materialized','forward',0,32)]
if args.isa=='default':variants += [('core_simd','forward',2,32)]
rows=[];rng=random.Random(731920+args.rep);heads=[12,24,48,96] if not args.pilot else [96]
for case in cases:
 full=case['x'];B=len(full['indices'])
 for H in heads:
  x={k:(v[:,:H].contiguous() if k not in ['cu','indices','oracle_state'] else v) for k,v in full.items()};initial=case['initial'][:,:H].contiguous();expected=full['oracle_state'][:,:H];pool=torch.zeros(B+1,H,128,128)
  def execute(v):
   name,kind,mode,c=v
   if kind=='update':return torch.ops.kda_system.update(x['normalized_k'],x['delta'],x['alpha'],pool,x['indices'],x['cu'],c,mode)
   return torch.ops.kda_system.forward(x['q'],x['k'],x['v'],x['g'],x['beta'],pool,x['indices'],x['cu'],c,mode)[0]
  def reset():pool[:B].copy_(initial)
  checks={}
  for v in variants:
   reset();z=execute(v);e={'state':error(pool[:B],expected),'untouched_slot':bool(torch.count_nonzero(pool[B:])==0)}
   if v[1]=='forward':e['output']=error(z,full['oracle_output'][:,:H])
   assert all(t['finite'] and t['normalized_rms']<.02 for t in e.values() if isinstance(t,dict)) and e['untouched_slot'],(case['name'],H,v,e)
   checks[v[0]]=e
  times={v[0]:[] for v in variants};orders=[]
  for window in range(7):
   order=variants.copy();rng.shuffle(order);orders.append([v[0] for v in order])
   for v in order:
    reset();t=time.perf_counter_ns();execute(v);times[v[0]].append((time.perf_counter_ns()-t)/1e6)
  rows.append({'case':case['name'],'scope':case['scope'],'lengths':case['lengths'],'sizes':case['sizes'],'trace_sha256':case['trace_sha256'],'heads':H,'batch':B,'variants':{k:{'median_ms':statistics.median(v),'windows_ms':v} for k,v in times.items()},'checks':checks,'orders':orders})
  result={'complete':False,'cores':args.cores,'rep':args.rep,'isa':args.isa,'affinity':affinity,'rows':rows,'worker_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'kernel_source_sha256':hashlib.sha256((root/'research/kda_system/kda_system.cpp').read_bytes()).hexdigest(),'ld_preload':os.environ.get('LD_PRELOAD','')};Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
  print('HEAD/CORE',case['name'],H,args.cores,{k:round(statistics.median(v),3) for k,v in times.items()},flush=True)
result['complete']=True;Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
