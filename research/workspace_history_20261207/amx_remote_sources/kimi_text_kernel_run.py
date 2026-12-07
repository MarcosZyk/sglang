"""Fresh-process 32/48/64/80/96-core text KDA checks, after serving smoke is idle."""
from pathlib import Path
import json,os,subprocess,sys,time
assert Path('/.dockerenv').exists()
report=Path('/workspace/reports/kimi_linear_e2e')
while not (report/'text_e2e_batch.json').exists():time.sleep(15)
assert json.loads((report/'text_e2e_batch.json').read_text())['complete']
assert (report/'trained_text_layer0.pt').exists()
env=os.environ.copy();env['LD_PRELOAD']='';env.pop('AMX_KIMI_CPU_PLUGIN',None);env.pop('PYTHONPATH',None)
subprocess.run([sys.executable,'research/kda_system/kimi_trained_text_validate.py'],cwd='/workspace',env=env,check=True)
for rep in [0,1]:
 for cores in [32,48,64,80,96]:
  subprocess.run([sys.executable,'research/kda_system/kimi_text_kernel_worker.py','--cores',str(cores),'--rep',str(rep)],cwd='/workspace',env=env,check=True)
print('COMPLETE PURE TEXT CORE GENERALIZATION CHECKS',flush=True)
