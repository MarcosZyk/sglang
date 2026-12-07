"""One complete A3B request captures actual bridge inputs, outside all timing."""
from pathlib import Path
import os,json,subprocess,signal,time,sys,urllib.request,fcntl,hashlib,datetime
assert Path('/.dockerenv').exists()
R=Path('/workspace');O=R/'reports/kda_system/bridge_diagnosis_20261109/capture';O.mkdir(exist_ok=False);plugin=O/'plugin';plugin.mkdir()
for f in (R/'research/kda_system/kimi_cpu_plugin_clean_diagnosis').glob('*.py'):
 (plugin/f.name).write_text(f.read_text().replace('diagnosis_model_runtime_clean','bridge_capture_runtime'))
files=[Path(__file__),R/'research/kda_system/bridge_capture_runtime.py',R/'research/kda_system/environment_model_runtime.py']+list(plugin.glob('*.py'))
(O/'plan.json').write_text(json.dumps(dict(frozen_before_request=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),hashes={str(f.relative_to(R)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},scope='Capture one real2048/O2 request from unchanged complete48B-A3B CPU model. Disk snapshots lie in capture request; no latency is treated as a performance result.'),indent=2)+'\n')
child=None
with (R/'reports/servegen_evaluation/.pipeline.lock').open('a+') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 from balanced_affinity import configure,verify
 cpus=configure(64)
 import torch
 torch.set_num_threads(64);torch.set_num_interop_threads(1);verify(64,cpus);os.sched_setaffinity(0,cpus)
 env={**os.environ,'LD_PRELOAD':'','PYTHONPATH':str(plugin),'AMX_KIMI_CPU_PLUGIN':'1','AMX_KIMI_KDA_VARIANT':'baseline','SGLANG_CPU_OMP_THREADS_BIND':','.join(map(str,cpus)),'OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','AMX_KIMI_AFFINITY_PATH':str(O/'scheduler_affinity.json'),'AMX_DIAG_CONTROL':str(O/'control.json'),'AMX_DIAG_PROFILE':str(O/'forward_profile.jsonl'),'AMX_BRIDGE_CAPTURE':str(O),'SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION':'false','SGLANG_DIAG_BYPASS_HEALTH_GENERATE':'1'}
 for key in ['OMP_PLACES','OMP_PROC_BIND','OMP_WAIT_POLICY','AMX_KIMI_CAPTURE_PATH','AMX_KIMI_PROFILE_PATH']:env.pop(key,None)
 (O/'control.json').write_text(json.dumps(dict(label='baseline_A',measurement='capture_only',profile=False)))
 launch=json.loads((R/'reports/servegen_evaluation/a3b/c64_r0_baseline_a0_launch.json').read_text());command=[sys.executable]+launch['command'][1:]
 requests=json.loads((R/'reports/servegen_evaluation/a3b/requests.json').read_text());ids=requests['fixed_length2048_output128_B1_r0']['input_ids'];assert len(ids)==2048
 status=dict(complete=False,command=command,input_tokens=2048,output_tokens=2,LD_PRELOAD='');(O/'status.json').write_text(json.dumps(status,indent=2)+'\n')
 try:
  with (O/'server.log').open('w') as log:
   child=subprocess.Popen(command,cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);deadline=time.monotonic()+900
   while True:
    assert child.poll() is None,'server failed before ready'
    try:
     with urllib.request.urlopen('http://127.0.0.1:30000/get_model_info',timeout=5) as f:info=json.load(f)
     assert info['model_type']=='kimi_linear';status['model_info']=info;break
    except Exception:
     assert time.monotonic()<deadline;time.sleep(5)
   body=json.dumps(dict(input_ids=ids,sampling_params=dict(max_new_tokens=2,temperature=0,ignore_eos=True))).encode()
   req=urllib.request.Request('http://127.0.0.1:30000/generate',data=body,headers={'Content-Type':'application/json'})
   with urllib.request.urlopen(req,timeout=900) as f:status['response']=json.load(f)
   assert (O/'conv.pt').exists() and (O/'norm.pt').exists();status.update(complete=True,capture_sha256={n:hashlib.sha256((O/n).read_bytes()).hexdigest() for n in ['conv.pt','norm.pt']});(O/'status.json').write_text(json.dumps(status,indent=2)+'\n')
   print('ACTUAL MODEL CAPTURE COMPLETE',status['capture_sha256'],flush=True)
 finally:
  if child and child.poll() is None:
   os.killpg(child.pid,signal.SIGTERM)
   try:child.wait(timeout=30)
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
