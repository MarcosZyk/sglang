"""Stronger control: generic row tiling/chunk tuning with outgoing-specific scratch."""
from pathlib import Path
import datetime,hashlib,json,os,subprocess
assert Path('/.dockerenv').exists()
root=Path('/workspace');r=root/'reports/kda_system/optimality';src=(root/'research/kda_system/optimality_worker.py').read_text();text=src.replace("choices=['calibration','evaluation','core']","choices=['evaluation'],default='evaluation'")
start=text.index(" if a.phase=='evaluation':\n  for name,lengths in");end=text.index('rows=[]',start);text=text[:start]+text[end:]
start=text.index(" if a.phase=='core':\n  variants=");end=text.index(' def reset():',start)
block=" variants=[(f'lean_C{C}_V{V}','new',C,16,V,0) for C,V in GRID]\n variants += [('selected','new',selected[0],28,selected[1],0),('optimized_fixed64','new',64,28,128,0)]\n"
text=text[:start]+block+text[end:];text=text.replace("'phase':a.phase,","'phase':'lean',").replace("'scope':'7 randomized windows;","'scope':'Independent stronger generic-lean control; 7 randomized windows;")
worker=root/'research/kda_system/optimality_lean_worker.py'
if worker.exists():assert worker.read_text()==text
else:worker.write_text(text)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
plan={'complete':True,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'cores':[32,48,64,80,96],'heads':[12,24,48,96],'replicates':3,'windows':7,'warmups':2,'worker_sha256':sha(worker),'policy_sha256':sha(r/'policy.json'),'kernel_sha256':sha(root/'research/kda_system/kda_optimality.cpp'),'classification':'Additional stronger control after the initial factorial revealed remaining transpose/pair benefits; selected policy and implementation are not retuned.','baseline':'Outgoing-specific workspace; conventional single-row scan and scalar gather; all 16 C/value-row choices are measured. Denominator is the best generic-lean configuration per process/cell.','candidate':'Previously frozen model-selected flags28, measured fresh in the same randomized process as all generic-lean controls.','scope':'All seven trained image geometries, four heads and all five core budgets; no full-model claim.'}
p=r/'lean_plan.json'
if p.exists():assert json.loads(p.read_text())['worker_sha256']==plan['worker_sha256']
else:p.write_text(json.dumps(plan,indent=2)+'\n')
assert json.loads((r/'layer_manifest.json').read_text())['complete'],'No benchmark overlap'
env=os.environ.copy();env.update(LD_PRELOAD='',PYTHONUNBUFFERED='1');env.pop('ONEDNN_MAX_CPU_ISA',None);env.pop('DNNL_MAX_CPU_ISA',None);manifest={'complete':False,'runs':[]}
for rep in range(3):
 for P in ([32,48,64,80,96] if rep%2==0 else [96,80,64,48,32]):
  path=r/f'lean_c{P}_r{rep}.json';log=path.with_suffix('.log')
  if path.exists():
   old=json.loads(path.read_text());assert old['complete'] and old['worker_source_sha256']==plan['worker_sha256'];code=0
  else:
   with log.open('w') as f:code=subprocess.call(['python',str(worker),'--cores',str(P),'--rep',str(rep),'--phase','evaluation','--output',str(path)],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
  manifest['runs'].append({'cores':P,'rep':rep,'code':code,'path':str(path.relative_to(root))});(r/'lean_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');assert code==0,log
  print('STRONGER GENERIC-LEAN PROCESS',len(manifest['runs']),'/15',P,rep,flush=True)
manifest['complete']=True;(r/'lean_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
