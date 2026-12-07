from pathlib import Path
import os,json,time,subprocess
assert Path('/.dockerenv').exists()
r=Path('/workspace/reports/kda_system');manifest={'complete':False,'runs':[],'scope':'Additional resource characterization on one fixed trained 1024-token image trace, no candidate/policy changes'}
while True:
 try:
  x=json.loads((r/'post_manifest.json').read_text())
  if any(z['code'] for z in x['runs']):raise RuntimeError('preceding experiment failed')
  if x['complete']:break
 except (FileNotFoundError,json.JSONDecodeError):pass
 time.sleep(10)
for threads in [1,4,32]:
 for rep in range(3):
  for isa in ['default','avx512']:
   env=os.environ.copy();env['OMP_NUM_THREADS']=str(threads)
   if isa=='avx512':env.update(ONEDNN_MAX_CPU_ISA='AVX512_CORE_BF16',DNNL_MAX_CPU_ISA='AVX512_CORE_BF16')
   command=['python','research/kda_system/native_bench.py','--threads',str(threads),'--rep',str(rep),'--isa',isa,'--only','large_observation'];print('START',threads,rep,isa,flush=True);start=time.monotonic()
   with (r/f'scaling_{isa}_t{threads}_r{rep}.log').open('w') as f:code=subprocess.call(command,cwd='/workspace',env=env,stdout=f,stderr=subprocess.STDOUT)
   manifest['runs'].append({'threads':threads,'rep':rep,'isa':isa,'code':code,'seconds':time.monotonic()-start,'command':command});(r/'scaling_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
   if code:raise RuntimeError('Scaling trial failed')
manifest['complete']=True;(r/'scaling_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
