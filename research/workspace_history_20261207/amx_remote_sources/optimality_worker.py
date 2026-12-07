"""Fresh, model-guided search and factorial ablation, separate from primary campaigns."""
from pathlib import Path
import argparse,os
assert Path('/.dockerenv').exists()
from balanced_affinity import configure,verify
p=argparse.ArgumentParser();p.add_argument('--cores',type=int,required=True);p.add_argument('--rep',type=int,required=True);p.add_argument('--phase',choices=['calibration','evaluation','core'],required=True);p.add_argument('--output',required=True);a=p.parse_args();cpus=configure(a.cores)
import hashlib,json,math,random,statistics,time,torch
from optimality_common import ROOT,REPORT,GRID,choose,work,predict
from complete_layer_impl import error
root=ROOT;torch.set_num_threads(a.cores);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
for name in ['kda_system','kda_optimality']:torch.ops.load_library(str(root/'.cache/torch_extensions'/name/(name+'.so')))
affinity=verify(a.cores,cpus);rng=random.Random(471922+a.rep);gen=torch.Generator().manual_seed(418630 if a.phase=='calibration' else 691502)
policy=json.loads((REPORT/'policy.json').read_text()) if a.phase!='calibration' else None
traces=json.loads((root/'reports/kda_system/native_traces.json').read_text())
def generated(lengths,H):
 T=sum(lengths);x={'normalized_k':torch.randn(T,H,128,generator=gen)*.08,'delta':torch.randn(T,H,128,generator=gen)*.1,'alpha':.96+.04*torch.rand(T,H,128,generator=gen),'cu':torch.tensor([0]+list(torch.tensor(lengths).cumsum(0).tolist()),dtype=torch.int32),'indices':torch.arange(len(lengths),dtype=torch.int32)}
 initial=torch.randn(len(lengths)+1,H,128,128,generator=gen)*.01
 return x,initial
cases=[]
if a.phase=='calibration':
 for L in [32,129,513]:
  for H in [12,96]:
   x,initial=generated([L],H);cases.append({'case':f'calibration_T{L}_H{H}','lengths':[L],'heads':H,'x':x,'initial':initial,'classification':'synthetic calibration; excluded from evaluation'})
else:
 for rec in traces['rows']:
  if a.phase=='core' and rec['name'] not in ['chat_square','large_observation','ragged_batch','four_requests']:continue
  path=root/rec['trace_path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==rec['trace_sha256'];full=torch.load(path,weights_only=True)
  for H in ([24,96] if a.phase=='core' else [12,24,48,96]):
   x={k:(v[:,:H].contiguous() if k not in ['cu','indices','oracle_state'] else v[:,:H].contiguous() if k=='oracle_state' else v) for k,v in full.items()}
   cases.append({'case':rec['name'],'lengths':rec['lengths'],'heads':H,'x':x,'initial':torch.zeros(len(x['indices'])+1,H,128,128),'trace_sha256':rec['trace_sha256'],'classification':'trained image activation'})
 if a.phase=='evaluation':
  for name,lengths in [('tail17',[17]),('tail65',[65]),('tail257',[257]),('long_burst',[2049]),('ragged_stress',[33,257,513])]:
   for H in [12,24,48,96]:
    x,initial=generated(lengths,H);cases.append({'case':name,'lengths':lengths,'heads':H,'x':x,'initial':initial,'classification':'synthetic tail/long/ragged stress; not trained visual evidence'})
rows=[]
for case in cases:
 x=case['x'];H=case['heads'];pool=case['initial'].clone();B=len(x['indices']);variants=[];selected=choose(policy,a.cores,case['lengths'],H) if policy else None
 if a.phase=='core':
  variants=[(f'core_grid_C{C}', 'core',C,7,0,0) for C in [16,32,64,128]]
  variants += [(f'core_tune{t}','core',32,t,0,0) for t in range(7)]
  variants += [('core_original','oldcore',32,7,0,0),('core_materialized16','oldcore',16,0,0,0),('core_materialized32','oldcore',32,0,0,0),('core_materialized64','oldcore',64,0,0,0),('core_simd','oldcore',32,2,0,0)]
 else:
  variants=[(f'grid_C{C}_V{V}','new',C,28,V,0) for C,V in GRID]
  if a.phase=='evaluation':
   variants += [(f'old_direct{C}','old',C,0,0,0) for C in [16,32,64]]+[(f'old_mat{C}','old',C,3,0,0) for C in [16,32,64]]+[(f'old_fp32{C}','old',C,1,0,0) for C in [16,32,64]]+[('old_simd','old',64,2,0,0)]
   variants += [(name,'new',64,f,128,0) for name,f in [('factor_WD',3),('factor_W',1),('factor_D',2),('source_direct',0),('lean_only',16),('blocked_only',4),('paired_only',8)]]
   variants += [('selected_lpt','new',selected[0],28,selected[1],2)]
 def reset():pool.copy_(case['initial'])
 def execute(v):
  name,kind,C,f,V,s=v
  if kind=='new':return torch.ops.kda_optimality.update(x['normalized_k'],x['delta'],x['alpha'],pool,x['indices'],x['cu'],C,f,V,s)
  if kind=='old':return torch.ops.kda_system.update(x['normalized_k'],x['delta'],x['alpha'],pool,x['indices'],x['cu'],C,f)
  if kind=='core':return torch.ops.kda_optimality.forward(x['q'],x['k'],x['v'],x['g'],x['beta'],pool,x['indices'],x['cu'],C,8,f)[0]
  return torch.ops.kda_system.forward(x['q'],x['k'],x['v'],x['g'],x['beta'],pool,x['indices'],x['cu'],C,f)[0]
 checks={}
 # Declared reference for synthetic outgoing is the independently validated original BF16 C64;
 # trained inputs retain their FP64 recurrence oracle.
 if 'oracle_state' in x:expected=x['oracle_state']
 else:
  reset();torch.ops.kda_system.update(x['normalized_k'],x['delta'],x['alpha'],pool,x['indices'],x['cu'],64,0);expected=pool[:B].clone()
 for v in variants:
  for _ in range(2):reset();z=execute(v)
  e={'state':error(pool[:B],expected),'untouched':torch.equal(pool[B:],case['initial'][B:])}
  if a.phase=='core':e['output']=error(z,x['oracle_output'])
  assert all(t['finite'] and t['normalized_rms']<.02 for t in e.values() if isinstance(t,dict)) and e['untouched'],(case['case'],H,v,e)
  checks[v[0]]=e
 times={v[0]:[] for v in variants};orders=[]
 for win in range(7):
  order=variants.copy();rng.shuffle(order);orders.append([v[0] for v in order])
  for v in order:
   reset();t=time.perf_counter_ns();execute(v);times[v[0]].append((time.perf_counter_ns()-t)/1e6)
 row={k:v for k,v in case.items() if k not in ['x','initial']};row.update({'variants':{k:{'windows_ms':v,'median_ms':statistics.median(v)} for k,v in times.items()},'checks':checks,'orders':orders})
 if selected:row['selected']={'chunk':selected[0],'rows':selected[1],'prediction_ms':predict(policy,a.cores,case['lengths'],H,*selected),'variant':f'grid_C{selected[0]}_V{selected[1]}'}
 rows.append(row)
 result={'complete':False,'phase':a.phase,'cores':a.cores,'rep':a.rep,'affinity':affinity,'rows':rows,'ld_preload':os.environ.get('LD_PRELOAD',''),'worker_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'kernel_source_sha256':hashlib.sha256((root/'research/kda_system/kda_optimality.cpp').read_bytes()).hexdigest(),'policy_sha256':hashlib.sha256((REPORT/'policy.json').read_bytes()).hexdigest() if policy else None,'scope':'7 randomized windows; two warmups; fresh process; resets excluded; finite grid minimum is posthoc oracle and never substituted for selected policy.'}
 Path(a.output).write_text(json.dumps(result,indent=2)+'\n');print(a.phase,a.cores,a.rep,case['case'],H,'selected',selected,flush=True)
result['complete']=True;Path(a.output).write_text(json.dumps(result,indent=2)+'\n')
