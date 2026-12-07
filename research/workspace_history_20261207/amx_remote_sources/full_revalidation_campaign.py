"""Complete original 21-case revalidation, then data-selected stage diagnosis.
Three independent loaded servers; five rotated arms including both reference A/A.
All program execution is Docker-only. Project standby pause/restore is external.
"""
from pathlib import Path
import argparse,concurrent.futures,datetime,fcntl,hashlib,importlib.util,json,os,random,signal,subprocess,sys,time,urllib.request
assert Path('/.dockerenv').exists()
R=Path('/workspace');C=R/'research/kda_system'
p=argparse.ArgumentParser();p.add_argument('--out',default='reports/kda_system/full_revalidation_20261110');p.add_argument('--freeze',action='store_true');p.add_argument('--audit',action='store_true');a=p.parse_args()
O=R/a.out;P=O/'plan.json';LABELS=['legacy_A','legacy_B','fixed_A','fixed_B','fixed_optimized']
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,obj):
 t=path.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2)+'\n');t.replace(path)
def verify_hashes(plan):
 for rel,h in plan['hashes'].items():assert digest(R/rel)==h,rel
 sg=Path(importlib.util.find_spec('sglang').origin).parent
 for rel,h in plan['sglang_source_sha256'].items():assert digest(sg/rel)==h,rel
if a.freeze:
 O.mkdir(exist_ok=False,parents=True);plugin=O/'plugin';plugin.mkdir()
 for f in (C/'kimi_cpu_plugin_clean_diagnosis').glob('*.py'):
  text=f.read_text().replace('diagnosis_model_runtime_clean','full_revalidation_runtime')
  if f.name=='kda_runtime.py':
   assert text.count('record_core(dict(tokens=T,')==1
   text=text.replace('record_core(dict(tokens=T,','record_core(dict(actual_variant=VARIANT,tokens=T,')
  if f.name=='sitecustomize.py':text=text.replace("sys.path.insert(0,'/workspace/research/kda_system')","sys.path.insert(0,'/workspace/research/kda_system')\n sys.path.insert(0,str(Path(__file__).parent))")
  (plugin/f.name).write_text(text)
 for n in ['full_revalidation_runtime.py','resident_bridge_v3.py']:(plugin/n).write_bytes((C/n).read_bytes())
 old=R/'reports/servegen_evaluation/a3b';original=json.loads((old/'plan.json').read_text());payload=json.loads((old/'requests.json').read_text());launch=json.loads((old/'c64_r0_baseline_a0_launch.json').read_text())
 assert len(original['cases'])==21 and original['fresh_server_processes']==3
 for rel,h in launch['kernel_library_sha256'].items():assert digest(R/rel)==h,rel
 names={n for c in original['cases'] for n in c['requests']};warm=original['pilot_cases'][0]['requests'][0];names.add(warm)
 write(O/'payload.json',{n:payload[n] for n in sorted(names)})
 orders=[]
 for rep in range(3):
  cases=list(original['cases']);random.Random(original['seed']+rep).shuffle(cases);items=[]
  for idx,case in enumerate(cases):
   shift=(rep+idx)%len(LABELS)
   for label in LABELS[shift:]+LABELS[:shift]:items.append(dict(case=case['case_id'],rep=rep,label=label,profile=False,geometry=True))
  orders.append(items)
 validation=R/'reports/kda_system/bridge_diagnosis_20261109/resident_v3_module_validation.json';v=json.loads(validation.read_text());assert v['complete'] and v['source_sha256']==digest(C/'resident_bridge_v3.py')
 files=[Path(__file__),C/'full_revalidation_runtime.py',C/'resident_bridge_v3.py',C/'full_revalidation_analyze.py',C/'balanced_affinity.py',C/'sglang_adapter_optimality.py',R/'.cache/affinity_probe/probe.so',R/'.cache/torch_extensions/kda_system/kda_system.so',R/'.cache/torch_extensions/kda_optimality/kda_optimality.so',R/'reports/kda_system/matched_long_context_20261109/analysis.json',O/'payload.json',validation]+list(plugin.glob('*.py'))
 plan=dict(frozen_before_timing=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),cores=64,independent_server_processes=3,cases=original['cases'],labels=LABELS,orders=orders,warmup_request=warm,original_command=launch['command'],sglang_source_sha256=launch['sglang_source_sha256'],original_main_plan_sha256=digest(old/'plan.json'),original_requests_sha256=digest(old/'requests.json'),model_revision=original['model_revision'],hashes={str(f.relative_to(R)):digest(f) for f in files},primary_comparisons={'all_integrated_repairs':['legacy_A','legacy_B','fixed_optimized'],'residual_core':['fixed_A','fixed_B','fixed_optimized'],'shared_bridge':['legacy_A','legacy_B','fixed_A','fixed_B']},scope='All21 original64-core cases and exact token IDs/output/cohort sizes, three independently restarted servers. Five rotated arms per case: legacy baseline A/A, resident-v3 baseline A/A, resident-v3 optimized tune7. CPU interference/preload/affinity fixes common to all arms. Previously unintegrated caller-owned output, lean KDA scratch and new scheduling candidates are not silently enabled. Stage/resource profiling OFF in primary latency matrix; optional lightweight actual-forward geometry has same-path observer controls. Original cohort medians and GM aggregation retained, with new contemporaneous A/A. Source geometry replays TEXT tokens, not native image inference.',diagnosis_rule='After completing the entire primary matrix, diagnose at most four cases with all three process ratios below1 and each candidate latency increase greater than contemporaneous reference A/A difference. Prioritize residual-core, then all-integrated-repairs. Diagnosis uses three rotated temporal A/A/A-B rounds, stage/resource profiling on; does not automatically attribute a stage delta to cache or modify implementation.')
 verify_hashes(plan);write(P,plan);print('FULL PLAN FROZEN:21 cases x3 fresh servers x5 arms =315 cohorts',flush=True);sys.exit(0)
plan=json.loads(P.read_text());verify_hashes(plan);payload=json.loads((O/'payload.json').read_text())
if a.audit:
 subprocess.run([sys.executable,str(C/'full_revalidation_analyze.py'),'--out',a.out,'--audit'],check=True,cwd=R);sys.exit(0)
S=O/'status.json';assert not S.exists(),'Existing attempt retained; use a fresh output directory'
status=dict(complete=False,verification_complete=False,diagnosis_complete=False,pid=os.getpid(),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=digest(P),active='waiting_lock',rows=[],warmups=[],observer_rows=[],diagnosis_rows=[],servers=[])
control=O/'control.json';base='http://127.0.0.1:30000';child=None

def save():write(S,status)
def get(endpoint):
 with urllib.request.urlopen(base+endpoint,timeout=5) as f:return json.load(f)
def set_control(label,measurement,profile=False,geometry=True):write(control,dict(label=label,measurement=measurement,profile=profile,geometry=geometry))
def stream(name,measurement,origin):
 c=payload[name];time.sleep(max(0,(origin-time.perf_counter_ns())/1e9));start=time.perf_counter_ns()
 body=dict(rid=measurement+'_'+name,input_ids=c['input_ids'],sampling_params=dict(max_new_tokens=c['output_tokens'],temperature=0,ignore_eos=True),stream=True)
 req=urllib.request.Request(base+'/generate',data=json.dumps(body,separators=(',',':')).encode(),headers={'Content-Type':'application/json'})
 events=[];final=None
 with urllib.request.urlopen(req,timeout=2400) as f:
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
 meta=final['meta_info'];assert meta['prompt_tokens']==len(c['input_ids']) and meta['completion_tokens']==c['output_tokens'] and meta.get('cached_tokens',0)==0,meta
 out=final['output_ids'];assert len(out)==c['output_tokens'];delta=events[-1]['tokens']-events[0]['tokens']
 return dict(request=name,input_tokens=len(c['input_ids']),output_tokens=c['output_tokens'],release_jitter_ms=(start-origin)/1e6,e2e_ms=(end-start)/1e6,ttft_ms=events[0]['ns']/1e6,tpot_ms=(events[-1]['ns']-events[0]['ns'])/1e6/delta if delta>0 else None,completed_from_origin_ms=(end-origin)/1e6,output_ids=out,output_sha256=hashlib.sha256(json.dumps(out).encode()).hexdigest(),events=events,meta=meta)
def generate(case,label,measurement,profile=False,geometry=True):
 set_control(label,measurement,profile,geometry);origin=time.perf_counter_ns()+50000000
 with concurrent.futures.ThreadPoolExecutor(max_workers=len(case['requests'])) as pool:
  futures=[pool.submit(stream,n,measurement,origin) for n in case['requests']];results=[f.result() for f in futures]
 row=dict(measurement=measurement,label=label,case=case['case_id'],profile_enabled=profile,geometry_enabled=geometry,offered_cohort_size=len(results),elapsed_ms=max(r['completed_from_origin_ms'] for r in results),requests=results)
 # Every completed cohort is durable before running subsequent measurements.
 with (O/'cohorts.jsonl').open('a') as f:f.write(json.dumps(row,separators=(',',':'))+'\n')
 return row

def stop_server():
 global child
 if child and child.poll() is None:
  os.killpg(child.pid,signal.SIGTERM)
  try:child.wait(timeout=30)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
 child=None
 for _ in range(30):
  try:get('/get_model_info')
  except Exception:return
  time.sleep(1)
 raise RuntimeError('Previous server still answers; no next launch allowed')
def interrupted(signum,frame):raise KeyboardInterrupt('Requested termination; preserving partial data and restoring project services')
signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
def analyze():subprocess.run([sys.executable,str(C/'full_revalidation_analyze.py'),'--out',a.out],cwd=R,env={**os.environ,'LD_PRELOAD':''},check=True)
save()
try:
 with (R/'reports/servegen_evaluation/.pipeline.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  before=json.loads((O/'service_before.json').read_text());paused=json.loads((O/'service_paused.json').read_text());by_name={x['name']:x for x in paused}
  for x in before:
   y=by_name[x['name']];assert x['state']['Pid']==y['state']['Pid'] and x['cpus']==y['cpus']
   if x['name'] in ['/amx-kimi-linear','/amx-sglang']:assert y['state']['Paused']
  from balanced_affinity import configure,verify
  cpus=configure(plan['cores'])
  import torch
  torch.set_num_threads(plan['cores']);torch.set_num_interop_threads(1)
  status['launch_affinity']=verify(plan['cores'],cpus);os.sched_setaffinity(0,cpus);save()
  receipt=json.loads((R/'reports/kimi_linear_e2e/model_receipt.json').read_text());assert receipt['complete'] and receipt['revision']==plan['model_revision']
  for n,z in receipt['files'].items():assert (R/'models/Kimi-Linear-48B-A3B-Instruct'/n).stat().st_size==z['size']
  cases={c['case_id']:c for c in plan['cases']}
  for rep,order in enumerate(plan['orders']):
   verify_hashes(plan);os.sched_setaffinity(0,cpus)
   geometry_path=O/f'geometry_r{rep}.jsonl';profile_path=O/f'profile_r{rep}.jsonl';affinity_path=O/f'scheduler_affinity_r{rep}.json'
   env={**os.environ,'LD_PRELOAD':'','PYTHONPATH':str(O/'plugin'),'AMX_KIMI_CPU_PLUGIN':'1','AMX_KIMI_KDA_VARIANT':'baseline','SGLANG_CPU_OMP_THREADS_BIND':','.join(map(str,cpus)),'OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','AMX_KIMI_AFFINITY_PATH':str(affinity_path),'AMX_DIAG_CONTROL':str(control),'AMX_DIAG_PROFILE':str(profile_path),'AMX_REVALIDATION_GEOMETRY':str(geometry_path),'SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION':'false','SGLANG_DIAG_BYPASS_HEALTH_GENERATE':'1'}
   for key in ['OMP_PLACES','OMP_PROC_BIND','OMP_WAIT_POLICY','AMX_KIMI_CAPTURE_PATH','AMX_KIMI_PROFILE_PATH','MALLOC_MMAP_THRESHOLD_','MALLOC_TRIM_THRESHOLD_']:env.pop(key,None)
   command=[sys.executable]+plan['original_command'][1:]
   set_control('legacy_A',f'loading_r{rep}');status['active']=dict(phase='loading_model',rep=rep);save()
   with (O/f'server_r{rep}.log').open('w') as log:
    child=subprocess.Popen(command,cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    launch=dict(rep=rep,pid=child.pid,command=command,environment={k:v for k,v in env.items() if k.startswith(('AMX_','OMP_','MKL_','SGLANG_')) or k=='LD_PRELOAD'});status['servers'].append(launch);save();deadline=time.monotonic()+900
    while True:
     if child.poll() is not None:raise RuntimeError('Server exited before readiness:'+str(child.returncode))
     try:
      info=get('/get_model_info');server=get('/server_info');assert info['model_type']=='kimi_linear' and not info['has_image_understanding'];assert server['device']=='cpu' and server['max_running_requests']==8 and server['disable_radix_cache'];launch.update(model_info=info,server_info=server);break
     except Exception:
      assert time.monotonic()<deadline,'Readiness deadline exceeded';time.sleep(5)
    warm=dict(case_id='warmup_original_1024',requests=[plan['warmup_request']])
    for label in LABELS:
     status['active']=dict(phase='warmup',rep=rep,label=label);save();row=generate(warm,label,f'warmup_r{rep}_{label}');row['rep']=rep;status['warmups'].append(row);save()
    affinity=json.loads(affinity_path.read_text());assert affinity['complete'] and sorted(affinity['worker_cpus'])==sorted(cpus) and all(n==1 for n in affinity['worker_affinity_counts']);launch['scheduler_affinity']=affinity
    maps=Path('/proc/'+str(affinity['pid'])+'/maps').read_text();libs=sorted({x.split()[-1] for x in maps.splitlines() if any(s in x for s in ['libgomp','libiomp','libjemalloc','libtcmalloc'])});assert len([x for x in libs if 'libgomp' in x])==1;launch['runtime_libraries']=libs;save()
    # Compare lightweight geometry on/off on the same fixed path, excluded from GM.
    observer_cases=['source_pure_text_p50','fixed_length2048_output128_B1']
    for cid in observer_cases:
     for enabled in ([False,True] if rep%2==0 else [True,False]):
      status['active']=dict(phase='observer_control',rep=rep,case=cid,geometry=enabled);save();row=generate(cases[cid],'fixed_A',f'observer_r{rep}_{cid}_{enabled}',geometry=enabled);row['rep']=rep;status['observer_rows'].append(row);save()
    for item in order:
     measurement=f"main_{item['case']}_r{rep}_{item['label']}";status['active']=dict(phase='verification',**item);save()
     row=generate(cases[item['case']],item['label'],measurement);row['rep']=rep;status['rows'].append(row);save()
     print('FULL REVALIDATION',len(status['rows']),'/315',item,'TTFT',[round(r['ttft_ms'],2) for r in row['requests']],'E2E',[round(r['e2e_ms'],2) for r in row['requests']],flush=True)
     if len(status['rows'])%5==0:analyze()
    if rep<2:stop_server()
   # Keep the last independently loaded server for diagnostics only after all315 main cohorts.
  assert len(status['rows'])==315;status['verification_complete']=True;status['active']='selecting_diagnostic_cases';save();analyze()
  selection=json.loads((O/'diagnosis_selection.json').read_text());write(O/'diagnosis_plan.json',dict(frozen_before_diagnostic_timing=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),primary_analysis_sha256=digest(O/'analysis.json'),selected=selection['selected'],rule=plan['diagnosis_rule']))
  for index,target in enumerate(selection['selected']):
   labels=target['reference_labels']+['fixed_optimized']
   for repeat in range(3):
    shift=(index+repeat)%3
    for label in labels[shift:]+labels[:shift]:
     item=dict(phase='diagnosis',case=target['case'],comparison=target['comparison'],rep=repeat,label=label);status['active']=item;save()
     row=generate(cases[target['case']],label,f"diagnosis_{index}_r{repeat}_{label}",profile=True);row.update(rep=repeat,comparison=target['comparison']);status['diagnosis_rows'].append(row);save()
     print('POST-VERIFICATION DIAGNOSIS',item,'E2E',[round(r['e2e_ms'],2) for r in row['requests']],flush=True)
   analyze()
  status.update(diagnosis_complete=True,complete=True,active=None,finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());save();analyze()
finally:
 try:stop_server()
 finally:
  if not status['complete']:status['error']='Campaign aborted; partial measurements excluded from full-matrix claim';save()
print('FULL REVALIDATION AND DATA-SELECTED DIAGNOSIS COMPLETE',flush=True)
