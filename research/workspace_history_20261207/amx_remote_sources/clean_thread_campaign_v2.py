from pathlib import Path
import os,json,datetime,fcntl,subprocess,random,sys
assert Path('/.dockerenv').exists()
R=Path('/workspace');O=R/'reports/kda_system/clean_diagnosis_20261109/thread_retry_ldclean';plan=json.loads((O/'plan.json').read_text())
status=dict(complete=False,pid=os.getpid(),waiting_lock=True,finished=[])
def save():(O/'status.json').write_text(json.dumps(status,indent=2)+'\n')
save()
try:
 with (R/'reports/servegen_evaluation/.pipeline.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);status['waiting_lock']=False;save()
  configs=[(c,r) for c in plan['cores'] for r in plan['reps']];random.Random(plan['seed']).shuffle(configs)
  for c,r in configs:
   status['active']=dict(cores=c,rep=r);save()
   with (O/f'c{c}_r{r}.log').open('w') as f:subprocess.run(['taskset','-c','0-119',sys.executable,str(R/'research/kda_system/clean_thread_worker_v2.py'),'--cores',str(c),'--rep',str(r)],env={**os.environ,'LD_PRELOAD':''},stdout=f,stderr=subprocess.STDOUT,check=True)
   status['finished'].append(status['active']);save();print('CLEAN THREAD PROCESS',len(status['finished']),'/9',flush=True)
 status['active']=None;status['complete']=True;status['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
except BaseException as e:status['error']=repr(e);save();raise
