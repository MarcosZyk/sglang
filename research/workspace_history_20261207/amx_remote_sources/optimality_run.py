"""Prespecified sequential experiment pipeline, with calibration before evaluation."""
from pathlib import Path
import datetime,hashlib,json,os,subprocess
assert Path('/.dockerenv').exists()
root=Path('/workspace');r=root/'reports/kda_system/optimality';r.mkdir(exist_ok=True);worker=root/'research/kda_system/optimality_worker.py'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
env=os.environ.copy();env.update(LD_PRELOAD='',PYTHONUNBUFFERED='1');env.pop('ONEDNN_MAX_CPU_ISA',None);env.pop('DNNL_MAX_CPU_ISA',None)
plan={'complete':True,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'cores':[32,48,64,80,96],'heads':[12,24,48,96],'chunks':[16,32,64,128],'value_rows':[16,32,64,128],'replicates':3,'windows':7,'warmups':2,'phases':['calibration','evaluation','core'],'worker_sha256':sha(worker),'kernel_sha256':sha(root/'research/kda_system/kda_optimality.cpp'),'predictions':['The current shared scratch is not workspace-minimal; reducing scratch/zero-fill removes setup and representation work without changing TMUL FLOPs.','Blocked Delta/state transpose improves contiguous source consumption; additional shuffle cost can offset gains, so controls isolate it.','Pair scanning removes odd-row FP32 staging without changing gate-product order.','Value-row tiles increase task supply but duplicate producer work and multiply BRGEMM calls; the CPU objective, unlike free parallelism, counts both.','Outgoing C lacks the quadratic solve term and may prefer C128; complete-core chunk optimum has gamma/C + nu*C and incoming packing.','A calibrated finite-space policy need not match measured oracle; report regret, regressions, raw latency and every configuration.'],'classification':'Separate new model-guided candidate/ablation experiment; earlier primary results and binaries remain immutable.','calibration':'B1, synthetic seed418630, T32/129/513, H12/96. Fit only calibration records, then freeze policy hash before any evaluation worker.','evaluation':'7 trained image cases plus 5 synthetic tails/long/ragged stress cases at all four heads and five core budgets. Factorial W/delta, individual scratch/transpose/pair components, all 16 (C,V) configurations, fresh old direct/materialized/FP32/SIMD controls.','core':'Four trained image cases, H24/96 and every core budget; all C16/32/64/128, 2^3 complete-core mechanisms at C32, and original C32/SIMD policy plus materialized16/32/64 and SIMD.'}
p=r/'plan.json'
if p.exists():assert json.loads(p.read_text())['worker_sha256']==plan['worker_sha256']
else:p.write_text(json.dumps(plan,indent=2)+'\n')
manifest={'complete':False,'runs':[]}
for phase in plan['phases']:
 if phase=='evaluation':
  if not (r/'policy.json').exists():subprocess.run(['python','research/kda_system/optimality_fit.py'],cwd=root,env=env,check=True)
  manifest['frozen_policy_sha256']=sha(r/'policy.json')
 for rep in range(3):
  for c in ([32,48,64,80,96] if rep%2==0 else [96,80,64,48,32]):
   path=r/f'{phase}_c{c}_r{rep}.json';log=path.with_suffix('.log')
   if path.exists():
    old=json.loads(path.read_text());assert old['complete'] and old['worker_source_sha256']==plan['worker_sha256'] and old['kernel_source_sha256']==plan['kernel_sha256'];code=0
   else:
    with log.open('w') as f:code=subprocess.call(['python',str(worker),'--cores',str(c),'--rep',str(rep),'--phase',phase,'--output',str(path)],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
   manifest['runs'].append({'phase':phase,'cores':c,'rep':rep,'code':code,'output':str(path.relative_to(root)),'log':str(log.relative_to(root))});(r/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');assert code==0,log
   print('OPTIMALITY PROCESS',len(manifest['runs']),'/45',phase,c,rep,flush=True)
manifest['complete']=True;(r/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print('OPTIMALITY SEARCH AND ABLATIONS COMPLETE',flush=True)
