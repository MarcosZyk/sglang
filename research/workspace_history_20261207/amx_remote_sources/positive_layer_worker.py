"""Timed real dense layer0, all operations, balanced physical cores."""
from pathlib import Path
import argparse,os
from balanced_affinity import configure,verify
p=argparse.ArgumentParser();p.add_argument('--cores',type=int,required=True);p.add_argument('--rep',type=int,required=True);p.add_argument('--output',required=True);args=p.parse_args();cpus=configure(args.cores)
import hashlib,json,random,statistics,time,torch
from complete_layer_impl import DenseLayer,weights,error,H,D,ROOT,REPORT
assert Path('/.dockerenv').exists();torch.set_num_threads(args.cores);torch.set_num_interop_threads(1);torch.set_grad_enabled(False);torch.ops.load_library(str(ROOT/'.cache/torch_extensions/kda_system/kda_system.so'));affinity=verify(args.cores,cpus);impl=DenseLayer(weights());validation=json.loads((REPORT/'complete_layer/positive_validation.json').read_text());assert validation['complete'];variants=[('policy',7,32),('materialized16',0,16),('materialized32',0,32),('materialized64',0,64),('simd',2,32)];rows=[];rng=random.Random(987720+args.rep)
for rec in validation['rows']:
 path=ROOT/rec['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==rec['sha256'];x=torch.load(path,weights_only=True);B=len(x['indices']);pool=torch.zeros(B+1,H,D,D)
 def reset():pool[:B].copy_(x['initial_state'])
 def execute(v):return impl.forward(x['hidden'],x['cu'],pool,x['indices'],cache=x['initial_conv'],mode=v[1],chunk=v[2])
 checks={}
 for v in variants:
  reset();z=execute(v);e={'output':error(z[0],x['output']),'state':error(pool[:B],x['state']),'block':error(z[1],x['block']),'untouched_slot':bool(torch.count_nonzero(pool[B:])==0)};assert all(t['finite'] and t['normalized_rms']<.02 for t in e.values() if isinstance(t,dict)) and e['untouched_slot'],(rec['name'],v,e);checks[v[0]]=e
 times={v[0]:[] for v in variants};orders=[]
 for win in range(7):
  order=variants.copy();rng.shuffle(order);orders.append([v[0] for v in order])
  for v in order:
   reset();t=time.perf_counter_ns();execute(v);times[v[0]].append((time.perf_counter_ns()-t)/1e6)
 rows.append({'case':rec['name'],'scope':rec['scope'],'lengths':rec['lengths'],'heads':H,'batch':B,'oracle_sha256':rec['sha256'],'checks':checks,'orders':orders,'variants':{k:{'median_ms':statistics.median(v),'windows_ms':v} for k,v in times.items()}})
 result={'complete':False,'cores':args.cores,'rep':args.rep,'affinity':affinity,'rows':rows,'worker_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'impl_sha256':hashlib.sha256((ROOT/'research/kda_system/complete_layer_impl.py').read_bytes()).hexdigest(),'scope':validation['scope'],'ld_preload':os.environ.get('LD_PRELOAD','')};Path(args.output).write_text(json.dumps(result,indent=2)+'\n');print('COMPLETE LAYER',rec['name'],args.cores,{k:round(statistics.median(v),3) for k,v in times.items()},flush=True)
result['complete']=True;Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
