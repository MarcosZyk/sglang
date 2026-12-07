"""Serial randomized allocator/workspace/layout causal controls on actual inputs."""
from pathlib import Path
import os,json,hashlib,datetime,fcntl,subprocess,random,sys
assert Path('/.dockerenv').exists()
R=Path('/workspace');O=R/'reports/kda_system/bridge_diagnosis_20261109/allocation';O.mkdir(exist_ok=False)
files=[Path(__file__),R/'research/kda_system/bridge_allocation_worker.py',R/'research/kda_system/balanced_affinity_causal.py',R/'research/kda_system/kimi_cpu_plugin_clean_diagnosis/fp32_conv.py',R/'.cache/affinity_probe/probe.so',R/'reports/kda_system/bridge_diagnosis_20261109/capture/conv.pt',R/'reports/kda_system/bridge_diagnosis_20261109/capture/norm.pt']
configs=[dict(cores=c,rep=r,allocator=m) for c in [32,48,64,80,96] for r in range(3) for m in ['default','retained']];random.Random(2026110931).shuffle(configs)
# Two pilot cells verify all numerical/ownership controls before the remaining sweep.
first=[dict(cores=64,rep=0,allocator=m) for m in ['default','retained']];configs=first+[c for c in configs if c not in first]
plan=dict(frozen_before_timing=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),hashes={str(f.relative_to(R)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},cores=[32,48,64,80,96],reps=[0,1,2],allocators=['default','retained'],lengths=[256,2048],windows=7,seed=2026110931,order=configs,scope='Actual first-layer complete A3B2048 request captures.32/48/64/80/96 balanced cores; identical source with default versus only MALLOC_MMAP_THRESHOLD_=1073741824, no preload or host change. Three independently initialized processes/arm/core, same-path original A/A, randomized call order. Fresh and continued output/state bitwise gates. Conv controls separately cache conversion/concatenation workspaces, preserve tokenmajor extended layout, inplace SiLU on exclusively owned new conv output, remove intermediate BF16 conversion; returned output always freshly owned. Norm resident FP32 workspace keeps operation order, includes both x conversions and returns fresh BF16 tensor. Workspace setup measured separately; real per-call allocation retained unless explicitly varied. Total operator wall/CPU/fault/schedstat, not phased-clock totals or end-to-end claims. Allocator retention is a diagnosis/deployment configuration, not KDA architectural novelty.')
(O/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');status=dict(complete=False,active='waiting_lock',finished=[],pid=os.getpid())
def save():(O/'status.json').write_text(json.dumps(status,indent=2)+'\n')
save()
try:
 with (R/'reports/servegen_evaluation/.pipeline.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  for c in configs:
   status['active']=c;save();env={**os.environ,'LD_PRELOAD':''}
   for k in ['MALLOC_MMAP_THRESHOLD_','MALLOC_TRIM_THRESHOLD_','MALLOC_ARENA_MAX','MALLOC_PERTURB_']:env.pop(k,None)
   if c['allocator']=='retained':env['MALLOC_MMAP_THRESHOLD_']='1073741824'
   with (O/f"c{c['cores']}_r{c['rep']}_{c['allocator']}.log").open('w') as f:
    subprocess.run(['taskset','-c','0-119',sys.executable,str(R/'research/kda_system/bridge_allocation_worker.py'),'--cores',str(c['cores']),'--rep',str(c['rep']),'--allocator',c['allocator']],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
   status['finished'].append(c);save();print('ACTUAL BRIDGE PROCESS',len(status['finished']),'/30',c,flush=True)
 status.update(complete=True,active=None,finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());save()
except BaseException as e:status['error']=repr(e);save();raise
