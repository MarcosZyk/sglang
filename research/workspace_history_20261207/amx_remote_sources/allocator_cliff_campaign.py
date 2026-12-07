from pathlib import Path
import os,json,hashlib,fcntl,subprocess,sys,datetime
R=Path('/workspace');assert Path('/.dockerenv').exists();O=R/'reports/kda_system/bridge_diagnosis_20261109/allocator_cliff';O.mkdir(exist_ok=False)
files=[Path(__file__),R/'research/kda_system/allocator_cliff_worker.py',R/'research/kda_system/balanced_affinity_causal.py',R/'.cache/affinity_probe/probe.so',R/'reports/kda_system/bridge_diagnosis_20261109/capture/norm.pt'];order=[dict(rep=r,allocator=m) for r in range(3) for m in (['default','retained'] if r%2==0 else ['retained','default'])]
(O/'plan.json').write_text(json.dumps(dict(frozen_before_timing=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),hashes={str(f.relative_to(R)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},order=order,scope='Direct glibc mallinfo2 hblks/hblkhd live-allocation and after-free deltas; identical allocate+zero path near32MiB with FP32 and BF16 giving different token thresholds. Increasing-size warmup/adaptive threshold history retained in all6 iterations. Three fresh processes/arm,64 balanced cores, default versus only MALLOC_MMAP_THRESHOLD_=1073741824; no host/preload change. Original norm2016/2047/2048 actual input prefixes after the allocation probes; same equation and weights. This diagnoses allocator-dependent byte-size cliffs, not cache capacity or algorithmic scaling. First iterations retained as cold/adaptive observations; steady data uses last3.'),indent=2)+'\n');status=dict(complete=False,active='waiting_lock',finished=[])
def save():(O/'status.json').write_text(json.dumps(status,indent=2)+'\n')
save()
try:
 with (R/'reports/servegen_evaluation/.pipeline.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  for c in order:
   status['active']=c;save();env={**os.environ,'LD_PRELOAD':''};env.pop('MALLOC_MMAP_THRESHOLD_',None);env.pop('MALLOC_TRIM_THRESHOLD_',None)
   if c['allocator']=='retained':env['MALLOC_MMAP_THRESHOLD_']='1073741824'
   with (O/f"r{c['rep']}_{c['allocator']}.log").open('w') as f:subprocess.run(['taskset','-c','0-119',sys.executable,str(R/'research/kda_system/allocator_cliff_worker.py'),'--rep',str(c['rep']),'--allocator',c['allocator']],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
   status['finished'].append(c);save();print('ALLOCATOR CLIFF PROCESS',len(status['finished']),'/6',c,flush=True)
 status.update(complete=True,active=None);save()
except BaseException as e:status['error']=repr(e);save();raise
