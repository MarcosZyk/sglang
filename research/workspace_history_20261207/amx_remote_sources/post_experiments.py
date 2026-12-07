from pathlib import Path
import os,time,json,subprocess
assert Path('/.dockerenv').exists()
r=Path('/workspace/reports/kda_system');manifest={'complete':False,'runs':[]}
while True:
 try:
  prev=json.loads((r/'native_run_manifest.json').read_text())
  if any(x['exit_code'] for x in prev['runs']):raise RuntimeError('Native experiment failure')
  if prev['complete']:break
 except (FileNotFoundError,json.JSONDecodeError):pass
 time.sleep(10)
def run(command,name,env=None):
 print('START',name,flush=True);start=time.monotonic()
 with (r/(name+'.log')).open('w') as f:code=subprocess.call(command,cwd='/workspace',env=env,stdout=f,stderr=subprocess.STDOUT)
 manifest['runs'].append({'command':command,'name':name,'code':code,'seconds':time.monotonic()-start});(r/'post_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 if code:raise RuntimeError(name+' failed')
 print('DONE',name,flush=True)
for threads in [16,64]:
 for rep in range(3):
  for isa in ['default','avx512']:
   env=os.environ.copy();env['OMP_NUM_THREADS']=str(threads)
   if isa=='avx512':env.update(ONEDNN_MAX_CPU_ISA='AVX512_CORE_BF16',DNNL_MAX_CPU_ISA='AVX512_CORE_BF16')
   run(['python','research/kda_system/extra_controls.py','--threads',str(threads),'--rep',str(rep),'--isa',isa],f'controls16_{isa}_t{threads}_r{rep}',env)
run(['python','research/kda_system/build_profile.py'],'build_profile')
run(['python','research/kda_system/phase_profile.py'],'phase_profile')
for isa in ['default','avx512']:run(['python','research/kda_system/isa_probe.py','--isa',isa],'probe_'+isa)
run(['python','research/kda_system/gemm_throughput.py'],'gemm_throughput')
manifest['complete']=True;(r/'post_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
