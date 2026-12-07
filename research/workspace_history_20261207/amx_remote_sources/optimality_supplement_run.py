"""Prespecified capped-ISA comparison and full outgoing mechanism factorial."""
from pathlib import Path
import datetime,hashlib,json,os,subprocess
assert Path('/.dockerenv').exists()
root=Path('/workspace');r=root/'reports/kda_system/optimality';src=(root/'research/kda_system/optimality_worker.py').read_text()
# Generate separate workers, leaving the initial frozen experiment unchanged.
for phase in ['cap','factorial']:
 text=src.replace("choices=['calibration','evaluation','core']","choices=['evaluation'],default='evaluation'")
 # Retain only trained cases and the same source/reset/timing protocol.
 start=text.index(" if a.phase=='evaluation':\n  for name,lengths in")
 end=text.index('rows=[]',start);text=text[:start]+text[end:]
 start=text.index(" if a.phase=='core':\n  variants=")
 end=text.index(' def reset():',start)
 if phase=='cap':
  block=" variants=[(f'cap_direct{C}','old',C,0,0,0) for C in [16,32,64]]+[(f'cap_mat{C}','old',C,3,0,0) for C in [16,32,64]]\n variants += [(f'grid_C{selected[0]}_V{selected[1]}','new',selected[0],28,selected[1],0),('cap_fixed64','new',64,28,128,0)]\n"
 else:
  block=" variants=[(f'components_{f}','new',64,f,128,0) for f in [0,4,8,12,16,20,24,28]]\n variants += [('factor_WD','new',64,3,128,0),('factor_W','new',64,1,128,0),('factor_D','new',64,2,128,0)]\n"
 text=text[:start]+block+text[end:]
 # Factorial needs only two contrasting head counts; cap covers all four.
 if phase=='factorial':text=text.replace("else [12,24,48,96]","else [12,96]")
 text=text.replace("'phase':a.phase,","'phase':'"+phase+"',")
 text=text.replace("'scope':'7 randomized windows;", "'scope':'Separate "+phase+" supplement; 7 randomized windows;")
 p=root/f'research/kda_system/optimality_{phase}_worker.py'
 if p.exists():assert p.read_text()==text
 else:p.write_text(text)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
plan={'complete':True,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'replicates':3,'cores':[32,48,64,80,96],'windows':7,'warmups':2,'workers':{phase:sha(root/f'research/kda_system/optimality_{phase}_worker.py') for phase in ['cap','factorial']},'cap':'AVX512_CORE_BF16, all seven trained images and H12/24/48/96. Six original BF16 controls plus exactly the AMX-model-selected shape under the cap. Cross-ISA runs are sequential processes.','factorial':'All seven images, H12/96, C64 V128; complete 2^3 matrix of scratch reduction, register transpose and paired scan, plus 2x2 W/delta materialization. Do not add component percentage improvements as independent effects.','scope':'Independent supplements; primary timing campaigns untouched.'}
p=r/'supplement_plan.json'
if p.exists():assert json.loads(p.read_text())['workers']==plan['workers']
else:p.write_text(json.dumps(plan,indent=2)+'\n')
assert json.loads((r/'manifest.json').read_text())['complete'],'No benchmark overlap'
manifest={'complete':False,'runs':[]}
for phase in ['cap','factorial']:
 env=os.environ.copy();env.update(LD_PRELOAD='',PYTHONUNBUFFERED='1');env.pop('ONEDNN_MAX_CPU_ISA',None);env.pop('DNNL_MAX_CPU_ISA',None)
 if phase=='cap':env.update(ONEDNN_MAX_CPU_ISA='AVX512_CORE_BF16',DNNL_MAX_CPU_ISA='AVX512_CORE_BF16')
 for rep in range(3):
  for c in ([32,48,64,80,96] if rep%2==0 else [96,80,64,48,32]):
   path=r/f'{phase}_c{c}_r{rep}.json';log=path.with_suffix('.log')
   if path.exists():
    old=json.loads(path.read_text());assert old['complete'] and old['worker_source_sha256']==plan['workers'][phase];code=0
   else:
    with log.open('w') as f:code=subprocess.call(['python',f'research/kda_system/optimality_{phase}_worker.py','--cores',str(c),'--rep',str(rep),'--phase','evaluation','--output',str(path)],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
   manifest['runs'].append({'phase':phase,'cores':c,'rep':rep,'code':code,'path':str(path.relative_to(root))});(r/'supplement_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');assert code==0,log
   print('SUPPLEMENT PROCESS',len(manifest['runs']),'/30',phase,c,rep,flush=True)
manifest['complete']=True;(r/'supplement_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
