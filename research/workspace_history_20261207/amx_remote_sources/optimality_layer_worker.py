"""Fresh full trained layer transfer of the new C32 core, without changing its boundary."""
from pathlib import Path
import argparse,os
assert Path('/.dockerenv').exists()
from balanced_affinity import configure,verify
p=argparse.ArgumentParser();p.add_argument('--cores',type=int,required=True);p.add_argument('--rep',type=int,required=True);p.add_argument('--output',required=True);a=p.parse_args();cpus=configure(a.cores)
import hashlib,json,random,statistics,time,torch
from complete_layer_impl import DenseLayer,weights,error,H,D,ROOT,REPORT
r=REPORT/'optimality';torch.set_num_threads(a.cores);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
for name in ['kda_system','kda_optimality']:torch.ops.load_library(str(ROOT/'.cache/torch_extensions'/name/(name+'.so')))
affinity=verify(a.cores,cpus);impl=DenseLayer(weights());validation=json.loads((REPORT/'complete_layer/validation.json').read_text());assert validation['complete']
variants=[('new_core32','new',32,7),('old_policy','old',32,7),('mat16','old',16,0),('mat32','old',32,0),('mat64','old',64,0),('simd','old',32,2)]
rows=[];rng=random.Random(921865+a.rep)
for rec in validation['rows']:
 path=ROOT/rec['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==rec['sha256'];x=torch.load(path,weights_only=True);B=len(x['indices']);pool=torch.zeros(B+1,H,D,D)
 def reset():pool[:B].copy_(x['initial_state'])
 def execute(v):
  if v[1]=='old':return impl.forward(x['hidden'],x['cu'],pool,x['indices'],cache=x['initial_conv'],mode=v[3],chunk=v[2])
  (q,k,vv,g,beta,gate),cache=impl.prepare(x['hidden'],x['cu'],x['initial_conv'])
  o,_=torch.ops.kda_optimality.forward(q,k,vv,g,beta,pool,x['indices'],x['cu'],32,7,7)
  out,block=impl.finish(x['hidden'],o,gate);return out,block,cache
 checks={}
 for v in variants:
  reset();z=execute(v);e={'output':error(z[0],x['output']),'state':error(pool[:B],x['state']),'block':error(z[1],x['block']),'untouched':bool(pool[B:].count_nonzero()==0)}
  assert all(t['finite'] and t['normalized_rms']<.02 for t in e.values() if isinstance(t,dict)) and e['untouched'],(rec['name'],v,e)
  checks[v[0]]=e
 times={v[0]:[] for v in variants};orders=[]
 for win in range(3):
  order=variants.copy();rng.shuffle(order);orders.append([v[0] for v in order])
  for v in order:
   reset();t=time.perf_counter_ns();execute(v);times[v[0]].append((time.perf_counter_ns()-t)/1e6)
 rows.append({'case':rec['name'],'lengths':rec['lengths'],'batch':B,'heads':H,'oracle_sha256':rec['sha256'],'checks':checks,'orders':orders,'variants':{k:{'median_ms':statistics.median(v),'windows_ms':v} for k,v in times.items()}})
 result={'complete':False,'cores':a.cores,'rep':a.rep,'affinity':affinity,'rows':rows,'ld_preload':os.environ.get('LD_PRELOAD',''),'worker_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'impl_sha256':hashlib.sha256((ROOT/'research/kda_system/complete_layer_impl.py').read_bytes()).hexdigest(),'kernel_sha256':hashlib.sha256((ROOT/'research/kda_system/kda_optimality.cpp').read_bytes()).hexdigest(),'scope':'Same complete trained dense K3 layer0 and input captures as prior validation; one untimed validated warmup and three randomized windows; no vision timing or full model.'}
 Path(a.output).write_text(json.dumps(result,indent=2)+'\n');print('NEW CORE LAYER TRANSFER',a.cores,a.rep,rec['name'],flush=True)
result['complete']=True;Path(a.output).write_text(json.dumps(result,indent=2)+'\n')
