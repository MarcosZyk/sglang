"""Serialize the posthoc transfer follow-up after all primary layer trials."""
from pathlib import Path
import json,os,subprocess,time
assert Path('/.dockerenv').exists();root=Path('/workspace');r=root/'reports/kda_system';env=os.environ.copy();env['LD_PRELOAD']=''
for k in ['ONEDNN_MAX_CPU_ISA','DNNL_MAX_CPU_ISA']:env.pop(k,None)
subprocess.run(['python','research/kda_system/prepare_positive_layer.py'],cwd=root,env=env,check=True)
ready=False
for _ in range(180):
 p=r/'complete_layer/manifest.json';q=r/'balanced_summary.json'
 if p.exists() and q.exists() and json.loads(p.read_text()).get('complete') and json.loads(q.read_text()).get('complete'):ready=True;break
 time.sleep(10)
assert ready,'Primary layers did not finish in bounded wait'
for script,extra in [('positive_layer_capture.py',[]),('positive_layer_validate.py',[]),('positive_layer_run.py',[]),('complete_layer_profile.py',['--cores','32']),('complete_layer_profile.py',['--cores','96'])]:
 print('FOLLOW-UP PHASE',script,extra,flush=True);subprocess.run(['python','research/kda_system/'+script]+extra,cwd=root,env=env,check=True)
