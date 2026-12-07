from pathlib import Path
import os,json,hashlib,datetime,fcntl,subprocess,random,sys
assert Path('/.dockerenv').exists()
R=Path('/workspace');O=R/'reports/kda_system/clean_diagnosis_20261109/output_reuse';O.mkdir(exist_ok=True)
status=dict(complete=False,pid=os.getpid(),waiting_lock=True,finished=[])
def save():(O/'status.json').write_text(json.dumps(status,indent=2)+'\n')
assert not (O/'status.json').exists();save()
try:
 with (R/'reports/servegen_evaluation/.pipeline.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);status['waiting_lock']=False;status['active']='build';save()
  code="""from pathlib import Path
import os
os.environ['MAX_JOBS']='1'
from torch.utils.cpp_extension import load
R=Path('/workspace');b=R/'.cache/torch_extensions/clean_output_reuse';b.mkdir(exist_ok=True)
load(name='clean_output_reuse',sources=[str(R/'research/kda_system/clean_output_reuse.cpp')],build_directory=str(b),extra_cflags=['-O3','-std=c++20','-march=native','-DCPU_CAPABILITY_AVX512','-fopenmp'],extra_ldflags=['-fopenmp'],is_python_module=False,verbose=True)
"""
  with (O/'build.log').open('w') as f:subprocess.run(['taskset','-c','30',sys.executable,'-c',code],env={**os.environ,'LD_PRELOAD':''},stdout=f,stderr=subprocess.STDOUT,check=True)
  files=['research/kda_system/clean_output_reuse_campaign.py','research/kda_system/clean_output_reuse_worker.py','research/kda_system/balanced_affinity_causal.py','research/kda_system/clean_output_reuse.cpp','.cache/torch_extensions/clean_output_reuse/clean_output_reuse.so','.cache/torch_extensions/kda_system/kda_system.so','reports/kimi_linear_e2e/trained_text_layer0.pt','reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt']
  plan=dict(frozen_before_timing=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),LD_PRELOAD='',cores=[32,64,96],reps=[0,1,2],wait='default',windows=7,window_ms=10,seed=2026110921,cases=[dict(name='T1_live',lengths=[1]),dict(name='T1024_live',lengths=[1024]),dict(name='T4096_live',lengths=[4096]),dict(name='ragged_invalid',lengths=[17,257],invalid_last=True)],hashes={f:hashlib.sha256((R/f).read_bytes()).hexdigest() for f in files},scope='Explicit caller-provided mutable contiguous output API; buffer allocation and contiguous precommit measured separately once, steady-state reuse includes all kernel work and preserves invalid-slot output semantics. Reusing the provided output deliberately overwrites that caller-owned buffer; no claim of unchanged fresh-return ownership. Unmodified original arithmetic and Scratch. Isolated output at::zeros versus at::empty plus producer writes, with zero output retained for invalid state slots. Primary complete-operator wall/CPU/fault/schedstat windows; original A/A and source-zero A/A expose source-copy differences. Fresh and continued state bitwise validation; invalid/ragged correctness. No cache or page placement attribution without matching observations. Both standby services paused externally; original source/binary retained.')
  (O/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
  with (O/'validation.log').open('w') as f:subprocess.run(['taskset','-c','30',sys.executable,str(R/'research/kda_system/clean_output_reuse_worker.py'),'--cores','1','--rep','0','--validate'],env={**os.environ,'LD_PRELOAD':''},stdout=f,stderr=subprocess.STDOUT,check=True)
  configs=[(c,r) for c in plan['cores'] for r in plan['reps']];random.Random(plan['seed']).shuffle(configs)
  for c,r in configs:
   status['active']=dict(cores=c,rep=r);save()
   with (O/f'c{c}_r{r}.log').open('w') as f:subprocess.run(['taskset','-c','0-119',sys.executable,str(R/'research/kda_system/clean_output_reuse_worker.py'),'--cores',str(c),'--rep',str(r)],env={**os.environ,'LD_PRELOAD':''},stdout=f,stderr=subprocess.STDOUT,check=True)
   status['finished'].append(status['active']);save();print('OUTPUT INIT PROCESS',len(status['finished']),'/9',flush=True)
 status['active']=None;status['complete']=True;status['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
except BaseException as e:status['error']=repr(e);save();raise
