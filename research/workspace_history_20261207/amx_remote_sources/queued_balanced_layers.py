"""Serialize compute experiments: finish kernel grid before layer validation/run."""
from pathlib import Path
import json,os,subprocess,time
assert Path('/.dockerenv').exists();root=Path('/workspace');r=root/'reports/kda_system';ready=False
for _ in range(180):
 p=r/'head_shape/manifest.json'
 if p.exists() and json.loads(p.read_text()).get('complete'):ready=True;break
 time.sleep(10)
assert ready,'Kernel grid did not complete in bounded 30-minute wait'
env=os.environ.copy();env['LD_PRELOAD']=''
for k in ['ONEDNN_MAX_CPU_ISA','DNNL_MAX_CPU_ISA']:env.pop(k,None)
for script in ['complete_layer_validate.py','complete_layer_run.py','balanced_summarize.py']:
 print('SERIAL PHASE',script,flush=True)
 subprocess.run(['python','research/kda_system/'+script],cwd=root,env=env,check=True)
