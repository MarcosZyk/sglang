from pathlib import Path
import time,json,subprocess,os
assert Path('/.dockerenv').exists()
r=Path('/workspace/reports/kda_system');manifest={'complete':False,'runs':[]}
def ready(file):
 try:return json.loads(file.read_text()).get('complete',False)
 except (FileNotFoundError,json.JSONDecodeError):return False
while not (ready(r/'run_manifest.json') and ready(r/'assets/selected_weights.json')):
 if (r/'run_manifest.json').exists():
  data=json.loads((r/'run_manifest.json').read_text())
  if any(x['code'] for x in data['runs']):raise RuntimeError('preceding benchmark failure')
 time.sleep(10)
print('Primary trials and selective download complete; starting native pipeline',flush=True)
def run(command,name,env=None):
 start=time.monotonic();print('START',name,flush=True)
 with (r/(name+'.log')).open('w') as f:code=subprocess.call(command,cwd='/workspace',env=env,stdout=f,stderr=subprocess.STDOUT)
 manifest['runs'].append({'command':command,'name':name,'exit_code':code,'seconds':time.monotonic()-start});(r/'native_run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 if code:raise RuntimeError(f'{name} failed')
 print('DONE',name,flush=True)
run(['python','research/kda_system/add_decode_history.py'],'history_setup')
run(['python','research/kda_system/prepare_native.py'],'prepare_native')
for threads in [16,64]:
 for rep in range(3):
  for isa in ['default','avx512']:
   env=os.environ.copy();env['OMP_NUM_THREADS']=str(threads)
   if isa=='avx512':env.update(ONEDNN_MAX_CPU_ISA='AVX512_CORE_BF16',DNNL_MAX_CPU_ISA='AVX512_CORE_BF16')
   run(['python','research/kda_system/native_bench.py','--threads',str(threads),'--rep',str(rep),'--isa',isa],f'native_{isa}_t{threads}_r{rep}',env)
run(['python','research/kda_system/long_history.py'],'long_history')
manifest['complete']=True;(r/'native_run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
