"""Prespecified complete-layer transfer; start only after the kernel study finishes."""
from pathlib import Path
import datetime,hashlib,json,os,subprocess
assert Path('/.dockerenv').exists()
root=Path('/workspace');r=root/'reports/kda_system/optimality';worker=root/'research/kda_system/optimality_layer_worker.py';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();env=os.environ.copy();env.update(LD_PRELOAD='',PYTHONUNBUFFERED='1');env.pop('ONEDNN_MAX_CPU_ISA',None);env.pop('DNNL_MAX_CPU_ISA',None)
assert json.loads((r/'manifest.json').read_text())['complete'],'Do not overlap controlled campaigns'
plan={'complete':True,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'cores':[32,64,96],'replicates':3,'windows':3,'warmups':1,'worker_sha256':sha(worker),'kernel_sha256':sha(root/'research/kda_system/kda_optimality.cpp'),'candidate':'C32 integrated policy with three packing/producer transformations; short streams retain SIMD. No layer-based tuning.','controls':['old C32/SIMD policy','materialized16','materialized32','materialized64','SIMD'],'scope':'Four retained trained complete-layer captures. Secondary transfer with fewer windows than the outgoing grid; raw process ranges reported.'}
p=r/'layer_plan.json'
if p.exists():assert json.loads(p.read_text())['worker_sha256']==plan['worker_sha256']
else:p.write_text(json.dumps(plan,indent=2)+'\n')
manifest={'complete':False,'runs':[]}
for rep in range(3):
 for c in ([32,64,96] if rep%2==0 else [96,64,32]):
  path=r/f'layer_c{c}_r{rep}.json';log=path.with_suffix('.log')
  if path.exists():
   old=json.loads(path.read_text());assert old['complete'] and old['worker_sha256']==plan['worker_sha256'];code=0
  else:
   with log.open('w') as f:code=subprocess.call(['python',str(worker),'--cores',str(c),'--rep',str(rep),'--output',str(path)],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
  manifest['runs'].append({'cores':c,'rep':rep,'code':code,'path':str(path.relative_to(root))});(r/'layer_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');assert code==0,log
  print('LAYER TRANSFER PROCESS',len(manifest['runs']),'/9',c,rep,flush=True)
manifest['complete']=True;(r/'layer_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
