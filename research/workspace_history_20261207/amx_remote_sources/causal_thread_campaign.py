from pathlib import Path
import os,json,hashlib,datetime,fcntl,subprocess,random,sys
assert Path('/.dockerenv').exists()
R=Path('/workspace');O=R/'reports/kda_system/causal_diagnosis_20261109/thread_cpu_probe'
status=dict(complete=False,pid=os.getpid(),waiting_lock=True,finished=[])
def save():(O/'status.json').write_text(json.dumps(status,indent=2)+'\n')
save()
try:
 with (R/'reports/servegen_evaluation/.pipeline.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);status['waiting_lock']=False;save()
  subprocess.run(['taskset','-c','30',sys.executable,str(R/'research/kda_system/build_causal_thread_timing.py')],check=True)
  files=['research/kda_system/causal_thread_worker.py','research/kda_system/balanced_affinity_causal.py','research/kda_system/causal_thread_timing.cpp','.cache/torch_extensions/causal_thread_timing/causal_thread_timing.so','.cache/torch_extensions/kda_system/kda_system.so','.cache/torch_extensions/kda_optimality/kda_optimality.so','reports/kimi_linear_e2e/trained_text_layer0.pt','reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt']
  plan=dict(frozen_before_timing=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),cores=[32,64,96],reps=[0,1,2],wait='PASSIVE',profile_pairs=12,seed=2026110909,hashes={f:hashlib.sha256((R/f).read_bytes()).hexdigest() for f in files},scope='Thread CPU versus wall time, context switches and caller schedstat. Exact trained L1024/L4096 with old flags0/7. Three fresh processes per core budget. Observer checks retain original A/A and conditional clocks on/off; diagnostic timing, not a replacement headline. No AMX miss counters inferred.')
  P=O/'plan.json';assert not P.exists();P.write_text(json.dumps(plan,indent=2)+'\n')
  with (O/'validation.log').open('w') as f:subprocess.run(['taskset','-c','30',sys.executable,str(R/'research/kda_system/causal_thread_worker.py'),'--cores','1','--rep','0','--validate'],stdout=f,stderr=subprocess.STDOUT,check=True)
  configs=[(c,r) for c in plan['cores'] for r in plan['reps']];random.Random(plan['seed']).shuffle(configs)
  for c,r in configs:
   status['active']=dict(cores=c,rep=r);save()
   with (O/f'c{c}_r{r}.log').open('w') as f:subprocess.run(['taskset','-c','0-119',sys.executable,str(R/'research/kda_system/causal_thread_worker.py'),'--cores',str(c),'--rep',str(r)],stdout=f,stderr=subprocess.STDOUT,check=True)
   status['finished'].append(status['active']);save();print('THREAD CLOCK PROCESS',len(status['finished']),'/9',flush=True)
 status['active']=None;status['complete']=True;status['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
except BaseException as e:status['error']=repr(e);save();raise
