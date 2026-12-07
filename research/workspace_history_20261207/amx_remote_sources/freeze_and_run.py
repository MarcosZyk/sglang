from pathlib import Path
import os,json,subprocess,time,hashlib,datetime
assert Path('/.dockerenv').exists()
r=Path('/workspace/reports/kda_system');p=r/'plan.json';plan=json.loads(p.read_text())
# Preserve original pilot plan; this version is fixed before any held-out measurement.
if not (r/'plan_pilot.json').exists():(r/'plan_pilot.json').write_bytes(p.read_bytes())
plan['policy']='Per-stream T<=16 SIMD, else canonical C32 AMX. Fixed on design-only crossover sweep.'
plan['source_sha256']=hashlib.sha256(Path('/workspace/research/kda_system/kda_system.cpp').read_bytes()).hexdigest();plan['freeze_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
plan['variants']=[v for v in plan['variants'] if not v['name'].startswith('canonical_')]+[{'name':f'canonical_{c}','kind':'forward','mode':8,'chunk':c} for c in [16,32,64]]
plan['metric']='Independent-process medians of 7 randomized windows; one untimed warmup per variant; state reset outside every timed call.'
p.write_text(json.dumps(plan,indent=2)+'\n')
manifest={'complete':False,'plan_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'runs':[],'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
for threads in plan['resources']:
 for rep in range(plan['replicates']):
  for isa in ['default','avx512']:
   env=os.environ.copy();env['OMP_NUM_THREADS']=str(threads);env['PYTHONUNBUFFERED']='1'
   if isa=='avx512':env.update(ONEDNN_MAX_CPU_ISA='AVX512_CORE_BF16',DNNL_MAX_CPU_ISA='AVX512_CORE_BF16')
   command=['python','research/kda_system/bench.py','--threads',str(threads),'--rep',str(rep),'--isa',isa];log=r/f'trial_{isa}_t{threads}_r{rep}.log';start=time.monotonic()
   print('START',isa,threads,rep,flush=True)
   with log.open('w') as f:code=subprocess.call(command,cwd='/workspace',env=env,stdout=f,stderr=subprocess.STDOUT)
   manifest['runs'].append({'threads':threads,'rep':rep,'isa':isa,'command':command,'code':code,'seconds':time.monotonic()-start,'log':str(log.relative_to('/workspace'))});(r/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
   if code:raise RuntimeError(f'Benchmark failed: {log}')
   print('DONE',isa,threads,rep,flush=True)
manifest['complete']=True;(r/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
