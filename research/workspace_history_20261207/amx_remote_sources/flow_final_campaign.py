"""Hold common benchmark lock through frozen independent-process comparisons."""
from pathlib import Path
import fcntl,hashlib,json,subprocess,sys,random,datetime,os
assert Path('/.dockerenv').exists()
R=Path('/workspace');O=R/'reports/kda_system/flow_exploration_20261110';plan=json.loads((O/'final_plan.json').read_text())
for rel,h in plan['hashes'].items():assert hashlib.sha256((R/rel).read_bytes()).hexdigest()==h,rel
status=dict(complete=False,pid=os.getpid(),finished=[],total=len(plan['configs']),active=None)
def save():(O/'final_status.json').write_text(json.dumps(status,indent=2)+'\n')
save()
with (R/'reports/servegen_evaluation/.pipeline.lock').open('a+') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 configs=list(plan['configs']);random.Random(plan['seed']).shuffle(configs)
 for c,r in configs:
  status['active']=[c,r];save()
  with (O/f'final_c{c}_r{r}.log').open('w') as f:
   subprocess.run([sys.executable,str(R/'research/kda_system/flow_final_worker.py'),'--cores',str(c),'--rep',str(r)],stdout=f,stderr=subprocess.STDOUT,check=True)
  status['finished'].append([c,r]);save();print('FINAL CONFIG',len(status['finished']),'/',len(configs),c,r,flush=True)
status['complete']=True;status['active']=None;status['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
