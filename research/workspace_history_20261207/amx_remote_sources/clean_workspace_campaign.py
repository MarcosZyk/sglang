from pathlib import Path
import os,json,hashlib,datetime,fcntl,subprocess,random,sys
assert Path('/.dockerenv').exists()
R=Path('/workspace');O=R/'reports/kda_system/clean_diagnosis_20261109/workspace';O.mkdir(exist_ok=True)
status=dict(complete=False,pid=os.getpid(),waiting_lock=True,finished=[])
def save():(O/'status.json').write_text(json.dumps(status,indent=2)+'\n')
assert not (O/'status.json').exists();save()
try:
 with (R/'reports/servegen_evaluation/.pipeline.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);status['waiting_lock']=False;status['active']='build';save()
  build_code="""from pathlib import Path
import os
assert Path('/.dockerenv').exists()
os.environ['MAX_JOBS']='1'
from torch.utils.cpp_extension import load
R=Path('/workspace');b=R/'.cache/torch_extensions/clean_workspace';b.mkdir(exist_ok=True)
load(name='clean_workspace',sources=[str(R/'research/kda_system/clean_workspace.cpp')],build_directory=str(b),extra_cflags=['-O3','-std=c++20','-march=native','-DCPU_CAPABILITY_AVX512','-fopenmp'],extra_ldflags=['-fopenmp'],is_python_module=False,verbose=True)
"""
  with (O/'build.log').open('w') as f:subprocess.run(['taskset','-c','30',sys.executable,'-c',build_code],env={**os.environ,'LD_PRELOAD':''},stdout=f,stderr=subprocess.STDOUT,check=True)
  files=['research/kda_system/clean_workspace_campaign.py','research/kda_system/clean_workspace_worker.py','research/kda_system/balanced_affinity_causal.py','research/kda_system/clean_workspace.cpp','.cache/torch_extensions/clean_workspace/clean_workspace.so','.cache/torch_extensions/kda_system/kda_system.so','.cache/torch_extensions/kda_optimality/kda_optimality.so','reports/kimi_linear_e2e/trained_text_layer0.pt','reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt']
  plan=dict(frozen_before_timing=True,LD_PRELOAD='',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),cores=[32,64,96],reps=[0,1,2],wait=['default','PASSIVE'],windows=7,window_ms=10,seed=2026110917,cases=[dict(name=f'T{t}_B{b}',length=t,batch=b) for t,b in [(1,1),(4,1),(16,1),(17,1),(1,8),(1024,1),(4096,1)]],hashes={f:hashlib.sha256((R/f).read_bytes()).hexdigest() for f in files},scope='Frozen isolated source; arithmetic/order preserved on each state row. Workspace0full/1short-lean/2cached-full/3cached-lean; grain and value partitions varied separately. Same-source full control and original A/A expose compilation/observer changes. All primary windows clocks-off, allocations included and state reset outside; joint thread-CPU/wall profiles separate. Multi-request B8 repeats trained token operands, not a production batch trace. Both overlapping project standby services paused by host Docker orchestration, no CPU settings changed.')
  (O/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');status['active']='validation';save()
  with (O/'validation.log').open('w') as f:subprocess.run(['taskset','-c','30',sys.executable,str(R/'research/kda_system/clean_workspace_worker.py'),'--cores','1','--rep','0','--wait','PASSIVE','--validate'],env={**os.environ,'LD_PRELOAD':''},stdout=f,stderr=subprocess.STDOUT,check=True)
  configs=[(c,w,r) for c in plan['cores'] for w in plan['wait'] for r in plan['reps']];random.Random(plan['seed']).shuffle(configs)
  for c,w,r in configs:
   status['active']=dict(cores=c,wait=w,rep=r);save()
   with (O/f'c{c}_{w}_r{r}.log').open('w') as f:subprocess.run(['taskset','-c','0-119',sys.executable,str(R/'research/kda_system/clean_workspace_worker.py'),'--cores',str(c),'--rep',str(r),'--wait',w],env={**os.environ,'LD_PRELOAD':''},stdout=f,stderr=subprocess.STDOUT,check=True)
   status['finished'].append(status['active']);save();print('WORKSPACE PROCESS',len(status['finished']),'/18',flush=True)
 status['active']=None;status['complete']=True;status['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
except BaseException as e:status['error']=repr(e);save();raise
