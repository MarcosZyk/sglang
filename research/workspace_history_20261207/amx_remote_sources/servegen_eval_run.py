"""Sequential fresh-process campaign over the declared compact subset."""
from pathlib import Path
import argparse,hashlib,json,os,random,shutil,subprocess,sys
assert Path('/.dockerenv').exists()
from servegen_scope import OUT,ROOT,SCOPE,SCOPE_SHA256,case_ids,receipt_complete
p=argparse.ArgumentParser();p.add_argument('--stage',choices=['kernel','layer','grid'],default='kernel');a=p.parse_args();env=os.environ.copy();env['LD_PRELOAD']=''
configs=[(c,r) for r in SCOPE['reps'] for c in SCOPE['cores']];random.Random(91051).shuffle(configs)
for cores,rep in configs:
 stem=f'{a.stage}_c{cores}_r{rep}';path=OUT/(stem+'.json')
 if a.stage=='grid':path=OUT/f'kernel_c{cores}_r{rep}_grid.json'
 if receipt_complete(path,a.stage,cores,rep):
  print('VERIFIED SELECTED COVERAGE',path.name,flush=True);continue
 if path.exists():
  archive=OUT/'archive/compact_superseded';archive.mkdir(parents=True,exist_ok=True)
  shutil.copy2(path,archive/(path.stem+'_'+hashlib.sha256(path.read_bytes()).hexdigest()[:12]+'.json'))
 worker='servegen_layer_worker.py' if a.stage=='layer' else 'servegen_kernel_worker.py'
 cmd=[sys.executable,str(ROOT/'research/kda_system'/worker),'--cores',str(cores),'--rep',str(rep),'--cases',','.join(case_ids(a.stage))]
 if a.stage=='grid':cmd+=['--grid']
 print('START',a.stage,cores,rep,'scope',SCOPE_SHA256,'cases',len(case_ids(a.stage)),flush=True)
 with (OUT/(stem+'.log')).open('w') as f:subprocess.run(cmd,env=env,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
 assert receipt_complete(path,a.stage,cores,rep);print('DONE',a.stage,cores,rep,flush=True)
print('COMPACT CAMPAIGN COMPLETE',a.stage,flush=True)
