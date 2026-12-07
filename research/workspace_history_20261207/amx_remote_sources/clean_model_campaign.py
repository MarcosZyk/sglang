"""Same-loaded-model crossover with baseline A/A control and nested timings."""
from pathlib import Path
import argparse,datetime,fcntl,hashlib,importlib.util,json,os,random,signal,subprocess,sys,time,urllib.request
assert Path('/.dockerenv').exists()
R=Path('/workspace');O=R/'reports/kda_system/clean_diagnosis_20261109/model';P=O/'model_plan.json';p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');a=p.parse_args()
if a.freeze:
 assert not P.exists()
 old=json.loads((R/'reports/servegen_evaluation/a3b/requests.json').read_text());ids=old['controlled_L4096_O32']['input_ids'];cases=[dict(name='L512_O32',input_ids=ids[:512],output_tokens=32),dict(name='L2048_O16',input_ids=ids[:2048],output_tokens=16),dict(name='L4096_O64',input_ids=ids[:4096],output_tokens=64)]
 order=[];labels=['baseline_A','baseline_B','optimized'];rng=random.Random(202611099);blocks=[(c,r) for c in cases for r in range(5)];rng.shuffle(blocks);rng.shuffle(labels)
 for case,rep in blocks:
  for label in labels[rep%3:]+labels[:rep%3]:order.append(dict(case=case['name'],rep=rep,label=label))
 files=['research/kda_system/clean_model_campaign.py','research/kda_system/diagnosis_model_runtime_clean.py']+[str(p.relative_to(R)) for p in (R/'research/kda_system/kimi_cpu_plugin_clean_diagnosis').glob('*.py')]+['.cache/torch_extensions/kda_system/kda_system.so','.cache/torch_extensions/kda_optimality/kda_optimality.so']
 plan=dict(frozen_before_timing=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),cores=64,cases=cases,order=order,seed=202611099,clean_environment='Both conflicting project standby servers paused externally; restoration guaranteed by Docker orchestration EXIT trap. Same-loaded-model repeated crossover;5 temporal rounds per case.',model_revision='e1df551a447157d4658b573f9a695d57658590e9',profile_overhead_case=dict(length=128,output=16),hashes={f:hashlib.sha256((R/f).read_bytes()).hexdigest() for f in files},scope='One complete trained model process; crossover/A-A causal diagnostic, not three independent server replicates. Same weights, seed, affinity and runtime for every label. baseline_A and baseline_B select identical original kernel. Nested phase wall-times overlap and are compared at matching boundaries, never added as independent components. Profile serialization/control read are outside model_forward_ns but inside HTTP timing. Fixed-length text diagnostic; no synthetic image claim.')
 P.write_text(json.dumps(plan,indent=2)+'\n');print('MODEL CROSSOVER FROZEN');sys.exit(0)
plan=json.loads(P.read_text());ph=hashlib.sha256(P.read_bytes()).hexdigest()
for rel,h in plan['hashes'].items():assert hashlib.sha256((R/rel).read_bytes()).hexdigest()==h,rel
status=dict(complete=False,pid=os.getpid(),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=ph,active='waiting_lock',rows=[],warmups=[])
S=O/'model_campaign_status.json';control=O/'model_control.json';profile=O/'model_forward_profile.jsonl';assert not S.exists() and not profile.exists()
def save():
 t=S.with_suffix('.tmp');t.write_text(json.dumps(status,indent=2)+'\n');t.replace(S)
def set_control(label,measurement,enabled=True):
 t=control.with_suffix('.tmp');t.write_text(json.dumps(dict(label=label,measurement=measurement,profile=enabled)));t.replace(control)
base='http://127.0.0.1:30000'
def get(endpoint):
 with urllib.request.urlopen(base+endpoint,timeout=5) as f:return json.load(f)
def generate(case,label,measurement,enabled=True):
 set_control(label,measurement,enabled)
 payload=dict(rid=measurement,input_ids=case['input_ids'],sampling_params=dict(max_new_tokens=case['output_tokens'],temperature=0,ignore_eos=True),stream=True)
 req=urllib.request.Request(base+'/generate',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
 start=time.perf_counter_ns();events=[];final=None
 with urllib.request.urlopen(req,timeout=600) as f:
  for raw in f:
   if not raw.startswith(b'data:'):continue
   data=raw[5:].strip()
   if data==b'[DONE]':break
   e=json.loads(data)
   if 'error' in e:raise RuntimeError(str(e['error']))
   count=e.get('meta_info',{}).get('completion_tokens',0)
   if count and (not events or count>events[-1]['tokens']):events.append(dict(tokens=count,ns=time.perf_counter_ns()-start))
   final=e
 end=time.perf_counter_ns();assert events and final
 meta=final['meta_info'];assert meta['prompt_tokens']==len(case['input_ids']) and meta['completion_tokens']==case['output_tokens'] and meta.get('cached_tokens',0)==0
 out=final['output_ids'];assert len(out)==case['output_tokens']
 return dict(measurement=measurement,label=label,case=case['name'],profile_enabled=enabled,e2e_ms=(end-start)/1e6,ttft_ms=events[0]['ns']/1e6,tpot_ms=(events[-1]['ns']-events[0]['ns'])/1e6/(events[-1]['tokens']-events[0]['tokens']),output_ids=out,output_sha256=hashlib.sha256(json.dumps(out).encode()).hexdigest(),events=events,meta=meta)
save();child=None
try:
 with (R/'reports/servegen_evaluation/.pipeline.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  from balanced_affinity import configure,verify
  cpus=configure(plan['cores'])
  import torch
  torch.set_num_threads(plan['cores']);torch.set_num_interop_threads(1);affinity=verify(plan['cores'],cpus);os.sched_setaffinity(0,cpus)
  status['launch_affinity']=affinity
  env={**os.environ,'LD_PRELOAD':'','PYTHONPATH':str(R/'research/kda_system/kimi_cpu_plugin_clean_diagnosis'),'AMX_KIMI_CPU_PLUGIN':'1','AMX_KIMI_KDA_VARIANT':'baseline','SGLANG_CPU_OMP_THREADS_BIND':','.join(map(str,cpus)),'OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','AMX_KIMI_AFFINITY_PATH':str(O/'model_scheduler_affinity.json'),'AMX_DIAG_CONTROL':str(control),'AMX_DIAG_PROFILE':str(profile),'SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION':'false','SGLANG_DIAG_BYPASS_HEALTH_GENERATE':'1'}
  for k in ['OMP_PLACES','OMP_PROC_BIND','OMP_WAIT_POLICY','AMX_KIMI_CAPTURE_PATH','AMX_KIMI_PROFILE_PATH']:env.pop(k,None)
  set_control('baseline_A','warmup_start')
  model=R/'models/Kimi-Linear-48B-A3B-Instruct';receipt=json.loads((R/'reports/kimi_linear_e2e/model_receipt.json').read_text());assert receipt['complete'] and receipt['revision']==plan['model_revision']
  for n,z in receipt['files'].items():assert (model/n).stat().st_size==z['size']
  command=[sys.executable,'-m','sglang.launch_server','--model-path',str(model),'--served-model-name','kimi-linear-48b-a3b','--device','cpu','--attention-backend','intel_amx','--dtype','bfloat16','--tp','1','--random-seed','20261108','--disable-overlap-schedule','--cuda-graph-backend-decode','disabled','--cuda-graph-backend-prefill','disabled','--disable-radix-cache','--mamba-radix-cache-strategy','no_buffer','--context-length','262144','--chunked-prefill-size','4096','--max-prefill-tokens','4096','--max-total-tokens','266240','--max-running-requests','8','--mem-fraction-static','0.85','--watchdog-timeout','1800','--trust-remote-code','--host','0.0.0.0','--port','30000']
  status.update(active='loading_model',command=command,environment={k:v for k,v in env.items() if k.startswith(('AMX_','OMP_','MKL_','SGLANG_CPU','SGLANG_ENABLE_HEALTH','SGLANG_DIAG'))});save()
  with (O/'model_server.log').open('w') as log:
   child=subprocess.Popen(command,cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);status['server_pid']=child.pid;save()
   deadline=time.monotonic()+600
   while True:
    if child.poll() is not None:raise RuntimeError('Server exited before readiness: '+str(child.returncode))
    try:
     info=get('/get_model_info');server=get('/server_info');assert info['model_type']=='kimi_linear' and server['device']=='cpu';status['model_info']=info;break
    except Exception:
     assert time.monotonic()<deadline,'Readiness deadline exceeded'
     time.sleep(5)
   cases={c['name']:c for c in plan['cases']}
   for c in plan['cases']:
    status['active']='warmup_'+c['name'];save();status['warmups'].append(generate(c,'baseline_A','warmup_'+c['name']));save()
   affinity=json.loads((O/'model_scheduler_affinity.json').read_text());assert affinity['complete'];status['scheduler_affinity']=affinity
   for item in plan['order']:
    measurement=f"diagnosis_{item['case']}_r{item['rep']}_{item['label']}";status['active']=item;save()
    row=generate(cases[item['case']],item['label'],measurement);row['rep']=item['rep'];status['rows'].append(row);save();print('MODEL CAUSAL',len(status['rows']),'/45',item,round(row['ttft_ms'],2),round(row['tpot_ms'],2),flush=True)
   overhead=dict(name='L128_O16_profile_overhead',input_ids=plan['cases'][0]['input_ids'][:128],output_tokens=16)
   status['profile_overhead_rows']=[]
   for rep in range(3):
    for enabled in ([False,True] if rep%2==0 else [True,False]):
     row=generate(overhead,'baseline_A',f'profile_overhead_r{rep}_{enabled}',enabled);row['rep']=rep;status['profile_overhead_rows'].append(row);save()
   status['complete']=True;status['active']=None;status['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
finally:
 if child and child.poll() is None:
  os.killpg(child.pid,signal.SIGTERM)
  try:child.wait(timeout=30)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
 if not status['complete']:status['error']='Campaign aborted; all partial measurements and server log retained';save()
print('MODEL CAUSAL CROSSOVER COMPLETE',flush=True)
