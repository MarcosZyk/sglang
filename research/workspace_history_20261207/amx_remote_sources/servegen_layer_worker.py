"""Complete trained layer evaluation on native mixed ServeGen surrogate payloads."""
from pathlib import Path
import argparse,os
assert Path('/.dockerenv').exists()
from balanced_affinity import configure,verify
p=argparse.ArgumentParser();p.add_argument('--cores',type=int,required=True);p.add_argument('--rep',type=int,required=True);p.add_argument('--cases',default='all');a=p.parse_args();cpus=configure(a.cores)
import hashlib,json,random,statistics,time,torch
from servegen_native import LayerRuntime,ROOT,OUT,H,D,error
torch.set_num_threads(a.cores);torch.set_num_interop_threads(1);torch.set_grad_enabled(False);affinity=verify(a.cores,cpus);runtime=LayerRuntime();capture=json.loads((OUT/'native_capture.json').read_text());assert capture['complete'];validation=json.loads((OUT/'native_validation.json').read_text());assert validation['complete'] and validation['capture_sha256']==hashlib.sha256((OUT/'native_capture.json').read_bytes()).hexdigest();records=[r for r in capture['rows'] if r['kind']=='quantile'];cases=[dict(name=r['name'],records=[r],family='single') for r in records]
# Batch members are distinct requests; input/state not duplicated to simulate batching.
for cls in ['text_heavy','mixed','image_heavy']:
 group=[r for r in records if r['name'].startswith(cls)];cases.append(dict(name=cls+'_B3',records=group,family='ragged_batch'))
cases.append(dict(name='three_modalities_B3',records=[next(r for r in records if r['name']==cls+'_p50') for cls in ['text_heavy','mixed','image_heavy']],family='heterogeneous_batch'))
if a.cases!='all':
 requested=a.cases.split(',');assert len(requested)==len(set(requested)) and set(requested)<=set(r['name'] for r in cases)
 cases=[r for r in cases if r['name'] in requested]
from servegen_scope import SCOPE_SHA256
rows=[];rng=random.Random(118122+a.rep);result=dict(complete=False,compact_scope_sha256=SCOPE_SHA256 if a.cases!='all' else None,selected_cases=[r['name'] for r in cases],cores=a.cores,rep=a.rep,affinity=affinity,rows=rows,capture_sha256=hashlib.sha256((OUT/'native_capture.json').read_bytes()).hexdigest(),worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),runtime_sha256=hashlib.sha256((ROOT/'research/kda_system/servegen_native.py').read_bytes()).hexdigest(),scope='Complete trained K3 dense layer0; native image/text activations. Same layer operations, earlier AMX core versus optimized core. Vision/preprocessing outside layer timing. Three randomized single-call windows; long layer calls exceed short operator timing scale. Fresh process repetitions. No full VLM answers or SGLang scheduler.')
for case in cases:
 hidden=[]
 for r in case['records']:
  path=ROOT/r['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256'];hidden.append(torch.load(path,weights_only=True)['hidden'])
 lengths=[len(x) for x in hidden];hidden=torch.cat(hidden);B=len(lengths);cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32);idx=torch.arange(B,dtype=torch.int32);initial=torch.zeros(B+1,H,D,D);pool=initial.clone()
 def execute(opt):return runtime.forward(hidden,cu,pool,idx,optimized=opt)
 pool.copy_(initial);base=execute(False);base_state=pool.clone();pool.copy_(initial);new=execute(True);checks=dict(output=error(new[0],base[0]),state=error(pool,base_state),untouched=bool(pool[B].count_nonzero()==0));assert checks['untouched'] and all(z['finite'] and z['normalized_rms']<.02 for z in checks.values() if isinstance(z,dict))
 times={k:[] for k in ['baseline','optimized']};phases={k:[] for k in times};orders=[]
 for w in range(3):
  order=['baseline','optimized'];rng.shuffle(order);orders.append(order)
  for variant in order:
   pool.copy_(initial);t=time.perf_counter_ns();output=execute(variant=='optimized');times[variant].append((time.perf_counter_ns()-t)/1e6);phases[variant].append(output[3])
 row=dict(name=case['name'],family=case['family'],source_request_ids=[r['source_request_id'] for r in case['records']],lengths=lengths,batch=B,checks=checks,orders=orders,phases_ms=phases,variants={k:dict(windows_ms=v,median_ms=statistics.median(v)) for k,v in times.items()});rows.append(row)
 (OUT/f'layer_c{a.cores}_r{a.rep}.json').write_text(json.dumps(result,indent=2)+'\n');print('SERVEGEN COMPLETE LAYER',a.cores,a.rep,case['name'],lengths,{k:round(statistics.median(v),3) for k,v in times.items()},flush=True)
 del hidden,base,new,output,pool,initial
result['complete']=True;(OUT/f'layer_c{a.cores}_r{a.rep}.json').write_text(json.dumps(result,indent=2)+'\n')
