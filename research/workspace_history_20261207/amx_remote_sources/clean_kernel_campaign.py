"""Frozen source-copy and dispatch diagnosis campaign, with shared timing lock."""
from pathlib import Path
import argparse,datetime,fcntl,hashlib,json,os,random,subprocess,sys
assert Path('/.dockerenv').exists()
R=Path('/workspace');O=R/'reports/kda_system/clean_diagnosis_20261109/kernel';p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');a=p.parse_args();P=O/'kernel_plan.json'
if a.freeze:
 assert not P.exists()
 files=['research/kda_system/clean_kernel_worker.py','research/kda_system/balanced_affinity_causal.py','research/kda_system/causal_diagnosis_v3.cpp','.cache/torch_extensions/causal_diagnosis_v3/causal_diagnosis_v3.so','.cache/torch_extensions/kda_system/kda_system.so','.cache/torch_extensions/kda_optimality/kda_optimality.so','reports/kimi_linear_e2e/trained_text_layer0.pt','reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt']
 plan=dict(frozen_before_timing=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),cores=[32,48,64,80,96],reps=[0,1,2],wait=['default','PASSIVE'],seed=202611099,windows=7,window_ms=20,cases=[dict(name='decode_B1',lengths=[1],heads=32,trace='reports/kimi_linear_e2e/trained_text_layer0.pt'),dict(name='decode_B8',lengths=[1]*8,heads=32),dict(name='trained_L1024',lengths=[1024],heads=32,trace='reports/kimi_linear_e2e/trained_text_layer0.pt'),dict(name='trained_L4096',lengths=[4096],heads=32,trace='reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt'),dict(name='ragged_H96',lengths=[17,257],heads=96)],hashes={f:hashlib.sha256((R/f).read_bytes()).hexdigest() for f in files},scope='Quiesced controls; both conflicting project standby services paused externally. Same unmodified binaries and source math. Causal diagnosis, not a new paper headline benchmark. Same-process original A/A and A/B; same-source flags isolate incoming packing, outgoing delta packing and paired scan. Instrumented vs uninstrumented checks timing perturbation. Dispatch-only scratch/grain controls have no valid KDA output.32/64/96 core anchors, default/PASSIVE process environments, three fresh processes per setting,7 randomized equal-count windows. All allocations included, state reset excluded. Wait-policy comparison is between matched process settings, not same-process adaptive environment switching.')
 P.write_text(json.dumps(plan,indent=2)+'\n');print('CAUSAL PLAN FROZEN');sys.exit(0)
plan=json.loads(P.read_text());ph=hashlib.sha256(P.read_bytes()).hexdigest();v=json.loads((O/'kernel_validation.json').read_text());assert v['complete'] and v['plan_sha256']==ph
status=dict(complete=False,pid=os.getpid(),plan_sha256=ph,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),finished=[],active=None)
def save():
 p=O/'kernel_campaign_status.json';p.write_text(json.dumps(status,indent=2)+'\n')
save()
try:
 with (R/'reports/servegen_evaluation/.pipeline.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  configs=[(c,w,r) for c in plan['cores'] for w in plan['wait'] for r in plan['reps']];random.Random(plan['seed']).shuffle(configs)
  for c,w,r in configs:
   status['active']=dict(cores=c,wait=w,rep=r);save()
   log=O/f'kernel_c{c}_{w}_r{r}.log'
   with log.open('w') as f:subprocess.run(['taskset','-c','0-119',sys.executable,str(R/'research/kda_system/clean_kernel_worker.py'),'--cores',str(c),'--rep',str(r),'--wait',w],cwd=R,env={**os.environ,'LD_PRELOAD':''},stdout=f,stderr=subprocess.STDOUT,check=True)
   status['finished'].append(status['active']);status['active']=None;save();print('CAUSAL TIMING',len(status['finished']),'/30',flush=True)
 status['complete']=True;status['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
except BaseException as e:status['error']=repr(e);save();raise
