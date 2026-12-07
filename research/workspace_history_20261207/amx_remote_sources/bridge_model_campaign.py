"""Matched original negative workloads in one complete loaded A3B server.
Run only inside Docker; externally pause the two competing project services.
"""
from pathlib import Path
import argparse,concurrent.futures,datetime,fcntl,hashlib,importlib.util,json,os,random,signal,subprocess,sys,time,urllib.request
assert Path('/.dockerenv').exists()
R=Path('/workspace');O=R/'reports/kda_system/bridge_model_20261109';P=O/'plan.json'
p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');a=p.parse_args()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if a.freeze:
 O.mkdir(exist_ok=False)
 source=R/'research/kda_system/kimi_cpu_plugin_clean_diagnosis';plugin=O/'plugin';plugin.mkdir()
 for f in source.glob('*.py'):
  s=f.read_text().replace('diagnosis_model_runtime_clean','bridge_model_runtime');(plugin/f.name).write_text(s)
 old=R/'reports/servegen_evaluation/a3b';requests=json.loads((old/'requests.json').read_text());original=json.loads((old/'plan.json').read_text())
 selected=['fixed_length2048_output128_B1','controlled_L4096_O32']
 cases=[c for c in original['cases'] if c['case_id'] in selected];assert len(cases)==len(selected)
 names={n for c in cases for n in c['requests']};payload={n:requests[n] for n in sorted(names)}
 # Warmup carries the longest shape, then a concurrent-cohort warmup covers actual
 # batching. Both are retained and excluded, matching the original explicit policy.
 warmups=[dict(case_id='warmup4096',requests=['controlled_L4096_O32']),dict(case_id='warmup2048',requests=['fixed_length2048_output128_B1_r0'])]
 payload['controlled_L4096_O32']=requests['controlled_L4096_O32']
 blocks=[(case,rep) for case in selected for rep in range(3)];rng=random.Random(2026110917);rng.shuffle(blocks)
 order=[];labels=['baseline_A','baseline_B','norm','conv','both']
 for case,rep in blocks:
  shift=(rep+selected.index(case))%len(labels)
  for label in labels[shift:]+labels[:shift]:order.append(dict(case=case,rep=rep,label=label,profile=True))
 # Profile-on/off at the exact same B1 workload checks observer effects on the
 # relevant boundary. Retained separately, never mixed into A/B comparisons.
 overhead=[]
 # Existing observer A/A retained separately in earlier campaigns; no extra requests here.
 files=[Path(__file__),R/'research/kda_system/bridge_model_runtime.py',R/'research/kda_system/resident_bridge.py',R/'research/kda_system/balanced_affinity.py',R/'research/kda_system/sglang_adapter_optimality.py',R/'.cache/affinity_probe/probe.so',R/'.cache/torch_extensions/kda_system/kda_system.so',R/'.cache/torch_extensions/kda_optimality/kda_optimality.so']+list(plugin.glob('*.py'))
 launch=json.loads((old/'c64_r0_baseline_a0_launch.json').read_text());sg=Path(importlib.util.find_spec('sglang').origin).parent
 for rel,h in launch['sglang_source_sha256'].items():assert digest(sg/rel)==h,rel
 for rel,h in launch['kernel_library_sha256'].items():assert digest(R/rel)==h,rel
 plan=dict(frozen_before_timing=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),cores=64,cases=cases,payload=payload,warmups=warmups,order=order,overhead=overhead,seed=2026110917,original_command=launch['command'],sglang_source_sha256=launch['sglang_source_sha256'],original_main_plan_sha256=digest(old/'plan.json'),original_requests_sha256=digest(old/'requests.json'),model_revision='e1df551a447157d4658b573f9a695d57658590e9',hashes={str(f.relative_to(R)):digest(f) for f in files},scope='Complete same-loaded48B-A3B CPU model, original2048/O128 and4096/O32 IDs. Three temporal rotated rounds with baseline_A/B, norm-only resident FP32 intermediates, conv-only resident input/concatenation plus inplace SiLU/direct cast, and both. All branches use the identical old kda_system C32/mode7 core; optimized tune7 is never selected. Fresh outputs remain owned by consumers; bounded three shapes/operator/thread scratch, setup included in warmup and retained. No allocator threshold change; paused standby services and cleared preload. Complete request, forward, conv/norm/core and caller/fault resources recorded. Output IDs must agree; this is a bridge-cost repair/ablation, not evidence that KDA core alone yields the model gain. Single loaded-model campaign, not multi-server reproduction.')
 P.write_text(json.dumps(plan,indent=2)+'\n');print('MATCHED PLAN FROZEN',len(order),'cohorts',flush=True);sys.exit(0)
plan=json.loads(P.read_text());ph=digest(P)
for rel,h in plan['hashes'].items():assert digest(R/rel)==h,rel
S=O/'status.json';control=O/'control.json';profile=O/'forward_profile.jsonl';assert not S.exists() and not profile.exists()
status=dict(complete=False,pid=os.getpid(),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=ph,active='waiting_lock',rows=[],warmups=[],overhead_rows=[])
def save():
 tmp=S.with_suffix('.tmp');tmp.write_text(json.dumps(status,indent=2)+'\n');tmp.replace(S)
def set_control(label,measurement,enabled=True):
 tmp=control.with_suffix('.tmp');tmp.write_text(json.dumps(dict(label=label,measurement=measurement,profile=enabled)));tmp.replace(control)
base='http://127.0.0.1:30000'
def get(endpoint):
 with urllib.request.urlopen(base+endpoint,timeout=5) as f:return json.load(f)
def stream(name,measurement,origin):
 c=plan['payload'][name];time.sleep(max(0,(origin-time.perf_counter_ns())/1e9))
 start=time.perf_counter_ns()
 body=dict(rid=measurement+'_'+name,input_ids=c['input_ids'],sampling_params=dict(max_new_tokens=c['output_tokens'],temperature=0,ignore_eos=True),stream=True)
 req=urllib.request.Request(base+'/generate',data=json.dumps(body,separators=(',',':')).encode(),headers={'Content-Type':'application/json'})
 events=[];final=None
 with urllib.request.urlopen(req,timeout=1800) as f:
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
 meta=final['meta_info'];assert meta['prompt_tokens']==len(c['input_ids']) and meta['completion_tokens']==c['output_tokens'] and meta.get('cached_tokens',0)==0
 out=final['output_ids'];assert len(out)==c['output_tokens']
 delta=events[-1]['tokens']-events[0]['tokens']
 return dict(request=name,input_tokens=len(c['input_ids']),output_tokens=c['output_tokens'],release_jitter_ms=(start-origin)/1e6,e2e_ms=(end-start)/1e6,ttft_ms=events[0]['ns']/1e6,tpot_ms=(events[-1]['ns']-events[0]['ns'])/1e6/delta if delta>0 else None,completed_from_origin_ms=(end-origin)/1e6,output_ids=out,output_sha256=hashlib.sha256(json.dumps(out).encode()).hexdigest(),events=events,meta=meta)
def generate(case,label,measurement,enabled=True):
 set_control(label,measurement,enabled);origin=time.perf_counter_ns()+50000000
 with concurrent.futures.ThreadPoolExecutor(max_workers=len(case['requests'])) as pool:
  futures=[pool.submit(stream,name,measurement,origin) for name in case['requests']]
  results=[f.result() for f in futures]
 return dict(measurement=measurement,label=label,case=case['case_id'],profile_enabled=enabled,offered_cohort_size=len(results),elapsed_ms=max(r['completed_from_origin_ms'] for r in results),requests=results)
save();child=None
try:
 with (R/'reports/servegen_evaluation/.pipeline.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  from balanced_affinity import configure,verify
  cpus=configure(plan['cores'])
  import torch
  torch.set_num_threads(plan['cores']);torch.set_num_interop_threads(1)
  status['launch_affinity']=verify(plan['cores'],cpus);os.sched_setaffinity(0,cpus)
  env={**os.environ,'LD_PRELOAD':'','PYTHONPATH':str(O/'plugin'),'AMX_KIMI_CPU_PLUGIN':'1','AMX_KIMI_KDA_VARIANT':'baseline','SGLANG_CPU_OMP_THREADS_BIND':','.join(map(str,cpus)),'OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','AMX_KIMI_AFFINITY_PATH':str(O/'scheduler_affinity.json'),'AMX_DIAG_CONTROL':str(control),'AMX_DIAG_PROFILE':str(profile),'SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION':'false','SGLANG_DIAG_BYPASS_HEALTH_GENERATE':'1'}
  for key in ['OMP_PLACES','OMP_PROC_BIND','OMP_WAIT_POLICY','AMX_KIMI_CAPTURE_PATH','AMX_KIMI_PROFILE_PATH']:env.pop(key,None)
  receipt=json.loads((R/'reports/kimi_linear_e2e/model_receipt.json').read_text());assert receipt['complete'] and receipt['revision']==plan['model_revision']
  for n,z in receipt['files'].items():assert (R/'models/Kimi-Linear-48B-A3B-Instruct'/n).stat().st_size==z['size']
  command=[sys.executable]+plan['original_command'][1:]
  status.update(active='loading_model',command=command,environment={k:v for k,v in env.items() if k.startswith(('AMX_','OMP_','MKL_','SGLANG_CPU','SGLANG_ENABLE_HEALTH','SGLANG_DIAG')) or k=='LD_PRELOAD'});set_control('baseline_A','warmup_start');save()
  with (O/'server.log').open('w') as log:
   child=subprocess.Popen(command,cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);status['server_pid']=child.pid;save();deadline=time.monotonic()+900
   while True:
    if child.poll() is not None:raise RuntimeError('Server exited before readiness: '+str(child.returncode))
    try:
     info=get('/get_model_info');server=get('/server_info');assert info['model_type']=='kimi_linear' and server['device']=='cpu';status.update(model_info=info,server_info=server);break
    except Exception:
     assert time.monotonic()<deadline,'Readiness deadline exceeded';time.sleep(5)
   cases={c['case_id']:c for c in plan['cases']}
   for c in plan['warmups']:
    for label in ['baseline_A','norm','conv','both']:
     status['active']='warmup_'+c['case_id']+'_'+label;save();status['warmups'].append(generate(c,label,'warmup_'+c['case_id']+'_'+label));save()
   affinity=json.loads((O/'scheduler_affinity.json').read_text());assert affinity['complete'];status['scheduler_affinity']=affinity
   # Record loaded runtime libraries for the actual scheduler; reject preloads.
   maps=Path('/proc/'+str(affinity['pid'])+'/maps').read_text();libs=sorted({x.split()[-1] for x in maps.splitlines() if any(s in x for s in ['libgomp','libiomp','libjemalloc','libtcmalloc'])})
   status['scheduler_runtime_libraries']=libs;assert len([x for x in libs if 'libgomp' in x])==1;save()
   for item in plan['order']:
    measurement=f"matched_{item['case']}_r{item['rep']}_{item['label']}";status['active']=item;save()
    row=generate(cases[item['case']],item['label'],measurement,item['profile']);row['rep']=item['rep'];status['rows'].append(row);save()
    print('BRIDGE MODEL',len(status['rows']),'/',len(plan['order']),item,'TTFT',[round(r['ttft_ms'],2) for r in row['requests']],'E2E',[round(r['e2e_ms'],2) for r in row['requests']],flush=True)
   for item in plan['overhead']:
    measurement=f"observer_r{item['rep']}_{item['profile']}";status['active']=item;save()
    row=generate(cases[item['case']],item['label'],measurement,item['profile']);row['rep']=item['rep'];status['overhead_rows'].append(row);save()
   status.update(complete=True,active=None,finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());save()
finally:
 if child and child.poll() is None:
  os.killpg(child.pid,signal.SIGTERM)
  try:child.wait(timeout=30)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
 if not status['complete']:status['error']='Campaign aborted; partial data and logs retained';save()
print('BRIDGE MODEL COMPLETE',flush=True)
