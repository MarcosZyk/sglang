"""Three-arm fair ServeGen minimal replay. All execution must be in Docker."""
from pathlib import Path
import datetime,fcntl,hashlib,importlib.util,json,os,signal,subprocess,sys,time,urllib.request
assert Path('/.dockerenv').exists()
R=Path('/workspace');C=R/'research/kda_system';sys.path.insert(0,str(C));D=R/os.environ.get('AMX_MINIMAL_OUT','reports/kda_system/servegen_minimal_v2_20261110');P=D/'plan.json';plan=json.loads(P.read_text());payload=json.loads((D/'payload.json').read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def verify_sources():
 for rel,h in plan['hashes'].items():assert sha(R/rel)==h,rel
 sg=Path(importlib.util.find_spec('sglang').origin).parent
 for rel,h in plan['sglang_source_sha256'].items():assert sha(sg/rel)==h,rel
verify_sources();S=D/'status.json';assert not S.exists(),'Use a new attempt rather than overwrite measurements'
s=dict(complete=False,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),plan_sha256=sha(P),active='waiting_lock',rows=[],warmups=[],observers=[],servers=[]);child=None;control=D/'control.json';base='http://127.0.0.1:30000'
def save():write(S,s)
def get(endpoint):
 with urllib.request.urlopen(base+endpoint,timeout=5) as f:return json.load(f)
def generate(case,label,measurement,geometry=True):
 # One pre-tokenized batched API call uses SGLang's single batched IPC dispatch.
 # All members have the same release clock; SSE index assigns each completion.
 write(control,dict(label=label,measurement=measurement,profile=False,geometry=geometry))
 names=case['requests'];qs=[payload[n] for n in names]
 assert len({q['output_tokens'] for q in qs})==1
 body=dict(rid=[measurement+'_'+n for n in names],input_ids=[q['input_ids'] for q in qs],sampling_params=dict(max_new_tokens=qs[0]['output_tokens'],temperature=0,ignore_eos=True),stream=True)
 req=urllib.request.Request(base+'/generate',data=json.dumps(body,separators=(',',':')).encode(),headers={'Content-Type':'application/json'})
 events=[[] for _ in names];final=[None for _ in names];completed=[None for _ in names]
 origin=time.perf_counter_ns()
 with urllib.request.urlopen(req,timeout=600) as f:
  for raw in f:
   if not raw.startswith(b'data:'):continue
   data=raw[5:].strip()
   if data==b'[DONE]':break
   e=json.loads(data);now=time.perf_counter_ns()-origin
   if 'error' in e:raise RuntimeError(str(e['error']))
   i=e['index'];assert 0<=i<len(names)
   meta=e.get('meta_info',{});assert meta['id']==body['rid'][i]
   n=meta.get('completion_tokens',0)
   if n and (not events[i] or n>events[i][-1]['tokens']):events[i].append(dict(tokens=n,ns=now))
   final[i]=e
   if meta.get('finish_reason') is not None:
    assert completed[i] is None;completed[i]=now
 results=[]
 for i,(name,q) in enumerate(zip(names,qs)):
  assert events[i] and final[i] and completed[i] is not None,(measurement,i,'missing completion')
  meta=final[i]['meta_info'];assert meta['prompt_tokens']==q['input_tokens'] and meta['completion_tokens']==q['output_tokens'] and meta.get('cached_tokens',0)==0
  out=final[i]['output_ids'];assert len(out)==q['output_tokens'];delta=events[i][-1]['tokens']-events[i][0]['tokens']
  results.append(dict(request=name,input_tokens=q['input_tokens'],output_tokens=q['output_tokens'],release_jitter_ms=0,ttft_ms=events[i][0]['ns']/1e6,e2e_ms=completed[i]/1e6,tpot_ms=(events[i][-1]['ns']-events[i][0]['ns'])/1e6/delta if delta else None,completed_from_origin_ms=completed[i]/1e6,output_ids=out,output_sha256=hashlib.sha256(json.dumps(out).encode()).hexdigest(),events=events[i],meta=meta))
 row=dict(case=case['case_id'],label=label,measurement=measurement,geometry_enabled=geometry,profile_enabled=False,submission='single_batched_input_ids_HTTP',offered_cohort_size=len(results),elapsed_ms=max(x['completed_from_origin_ms'] for x in results),requests=results)
 with (D/'cohorts.jsonl').open('a') as f:f.write(json.dumps(row,separators=(',',':'))+'\n')
 return row

def stop_server():
 global child
 if child and child.poll() is None:
  try:os.killpg(child.pid,signal.SIGTERM)
  except ProcessLookupError:pass
  try:child.wait(timeout=30)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
 child=None
 for _ in range(30):
  try:get('/get_model_info')
  except Exception:return
  time.sleep(1)
 raise RuntimeError('Previous benchmark server still answers')
def interrupted(sig,frame):
 # Release HTTP futures before ThreadPoolExecutor tries to join them.
 if child and child.poll() is None:
  try:os.killpg(child.pid,signal.SIGTERM)
  except ProcessLookupError:pass
 raise KeyboardInterrupt('Campaign interrupted; partial data retained')
signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
def analyze():subprocess.run([sys.executable,str(C/'serving_layer_ablation_20261126/analyze_serving.py')],cwd=R,env={**os.environ,'LD_PRELOAD':''},check=True)
save()
try:
 with (R/'reports/servegen_evaluation/.pipeline.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  before=json.loads((D/'service_before.json').read_text());paused=json.loads((D/'service_paused.json').read_text());by_name={x['name']:x for x in paused}
  for x in before:
   y=by_name[x['name']];assert x['state']['Pid']==y['state']['Pid'] and x['cpus']==y['cpus']
   if x['name'] in ['/amx-kimi-linear','/amx-sglang'] and x['state']['Running'] and not x['state']['Paused']:assert y['state']['Paused']
  from balanced_affinity import configure,verify
  cpus=configure(64)
  import torch
  torch.set_num_threads(64);torch.set_num_interop_threads(1);s['launch_affinity']=verify(64,cpus);os.sched_setaffinity(0,cpus);save()
  receipt=json.loads((R/'reports/kimi_linear_e2e/model_receipt.json').read_text());assert receipt['complete'] and receipt['revision']==plan['model_revision']
  for name,x in receipt['files'].items():assert (R/'models/Kimi-Linear-48B-A3B-Instruct'/name).stat().st_size==x['size']
  cases={c['case_id']:c for c in plan['cases']}
  for rep,order in enumerate(plan['orders']):
   verify_sources();os.sched_setaffinity(0,cpus);affinity_path=D/f'affinity_r{rep}.json'
   env={**os.environ,'LD_PRELOAD':'','PYTHONPATH':str(D/'plugin'),'AMX_KIMI_CPU_PLUGIN':'1','AMX_KIMI_KDA_VARIANT':'baseline','SGLANG_CPU_OMP_THREADS_BIND':','.join(map(str,cpus)),'OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','AMX_KIMI_AFFINITY_PATH':str(affinity_path),'AMX_DIAG_CONTROL':str(control),'AMX_DIAG_PROFILE':str(D/f'profile_r{rep}.jsonl'),'AMX_REVALIDATION_GEOMETRY':str(D/f'geometry_r{rep}.jsonl'),'SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION':'false','SGLANG_DIAG_BYPASS_HEALTH_GENERATE':'1'}
   for key in ['OMP_PLACES','OMP_PROC_BIND','OMP_WAIT_POLICY','AMX_KIMI_CAPTURE_PATH','AMX_KIMI_PROFILE_PATH','MALLOC_MMAP_THRESHOLD_','MALLOC_TRIM_THRESHOLD_']:env.pop(key,None)
   command=[sys.executable]+plan['original_command'][1:];write(control,dict(label='fixed_A',measurement=f'loading_r{rep}',profile=False,geometry=True));s['active']=dict(phase='loading_model',rep=rep);save()
   with (D/f'server_r{rep}.log').open('w') as log:
    child=subprocess.Popen(command,cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);launch=dict(rep=rep,pid=child.pid,command=command,environment={k:v for k,v in env.items() if k.startswith(('AMX_','OMP_','MKL_','SGLANG_')) or k=='LD_PRELOAD'});s['servers'].append(launch);save();deadline=time.monotonic()+900
    while True:
     if child.poll() is not None:raise RuntimeError('Server exited before readiness:'+str(child.returncode))
     try:
      info=get('/get_model_info');server=get('/server_info');assert info['model_type']=='kimi_linear' and not info['has_image_understanding'] and server['device']=='cpu' and server['max_running_requests']==8 and server['disable_radix_cache'];launch.update(model_info=info,server_info=server);break
     except Exception:
      assert time.monotonic()<deadline,'Readiness timeout';time.sleep(5)
    for label in plan['labels']:
     s['active']=dict(phase='warmup',rep=rep,label=label);save();row=generate(dict(case_id='warmup1024',requests=[plan['warmup_request']]),label,f'warmup_r{rep}_{label}');row['rep']=rep;s['warmups'].append(row);save()
    affinity=json.loads(affinity_path.read_text());assert affinity['complete'] and sorted(affinity['worker_cpus'])==sorted(cpus) and all(x==1 for x in affinity['worker_affinity_counts']);launch['scheduler_affinity']=affinity
    maps=Path('/proc/'+str(affinity['pid'])+'/maps').read_text();libs=sorted({x.split()[-1] for x in maps.splitlines() if any(t in x for t in ['libgomp','libiomp','libjemalloc','libtcmalloc'])});assert len([x for x in libs if 'libgomp' in x])==1;launch['runtime_libraries']=libs;save()
    for enabled in ([False,True] if rep%2==0 else [True,False]):
     s['active']=dict(phase='observer_control',rep=rep,geometry=enabled);save();row=generate(cases['M_B1'],'fixed_A',f'observer_r{rep}_{enabled}',enabled);row['rep']=rep;s['observers'].append(row);save()
    for item in order:
     s['active']=dict(phase='measurement',**item);save();row=generate(cases[item['case']],item['label'],f"main_{item['case']}_r{rep}_{item['label']}");row['rep']=rep;s['rows'].append(row);save()
     print('MINIMAL FAIR REPLAY',len(s['rows']),'/54',item,'E2E',[round(q['e2e_ms'],2) for q in row['requests']],flush=True)
     if len(s['rows'])%3==0:analyze()
   stop_server()
  assert len(s['rows'])==54;s.update(complete=True,active=None,finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());save();analyze()
finally:
 try:stop_server()
 finally:
  if not s['complete']:s['error']='Campaign aborted; partial data retained';save()
print('SERVEGEN MINIMAL FAIR REPLAY COMPLETE',flush=True)
