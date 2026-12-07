from pathlib import Path
import os,json,hashlib,datetime,fcntl,subprocess,sys,random
R=Path('/workspace');assert Path('/.dockerenv').exists();O=R/'reports/kda_system/bridge_diagnosis_20261109/layout';O.mkdir(exist_ok=False)
files=[Path(__file__),R/'research/kda_system/bridge_layout_worker.py',R/'research/kda_system/balanced_affinity_causal.py',R/'research/kda_system/kimi_cpu_plugin_clean_diagnosis/fp32_conv.py',R/'.cache/affinity_probe/probe.so',R/'reports/kda_system/bridge_diagnosis_20261109/capture/conv.pt']
order=[dict(cores=c,rep=r) for c in [32,48,64,80,96] for r in range(3)];random.Random(2026110939).shuffle(order)
(O/'plan.json').write_text(json.dumps(dict(frozen_before_timing=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),hashes={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},seed=2026110939,order=order,scope='Same combined resident FP32 conv implementation, exact same data/state/weights/arithmetic/ownership/CPU set; change only extended input stride from CM to TM. Both layout paths have A/A controls beside original A/A.9 rotated windows,3 processes/core,5 balanced core budgets. ATen route/memory profiles after timed windows identify hidden layout conversions. Default allocator, no preload. This isolates layout effects; it does not retroactively explain old0.975 GM.'),indent=2)+'\n');status=dict(complete=False,active='waiting_lock',finished=[])
def save():(O/'status.json').write_text(json.dumps(status,indent=2)+'\n')
save()
try:
 with (R/'reports/servegen_evaluation/.pipeline.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  for c in order:
   status['active']=c;save()
   with (O/f"c{c['cores']}_r{c['rep']}.log").open('w') as f:subprocess.run(['taskset','-c','0-119',sys.executable,str(R/'research/kda_system/bridge_layout_worker.py'),'--cores',str(c['cores']),'--rep',str(c['rep'])],env={**os.environ,'LD_PRELOAD':''},stdout=f,stderr=subprocess.STDOUT,check=True)
   status['finished'].append(c);save();print('LAYOUT PROCESS',len(status['finished']),'/15',c,flush=True)
 status.update(complete=True,active=None);save()
except BaseException as e:status['error']=repr(e);save();raise
