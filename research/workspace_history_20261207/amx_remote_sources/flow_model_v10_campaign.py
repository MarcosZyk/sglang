"""Minimal SGLang full-model control: one load, twenty-four measured cohorts.

Parent orchestration owns standby pause/restoration. This controller creates and
terminates only its own server process group and holds the shared pipeline lock.
"""
from pathlib import Path
import datetime,fcntl,hashlib,importlib.util,json,os,signal,subprocess,sys,time,urllib.request
assert Path('/.dockerenv').exists()
R=Path('/workspace');C=R/'research/kda_system'
D=R/os.environ.get('AMX_FLOW_MODEL_OUT','reports/kda_system/flow_model_v10_20261110')
P=D/'plan.json';plan=json.loads(P.read_text());payload=json.loads((D/'payload.json').read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def verify_sources():
 for rel,h in plan['hashes'].items():assert sha(R/rel)==h,rel
 sg=Path(importlib.util.find_spec('sglang').origin).parent
 for rel,h in plan['sglang_source_sha256'].items():assert sha(sg/rel)==h,rel
verify_sources();S=D/'status.json';assert not S.exists(),'Use a fresh attempt rather than overwrite timings'
s=dict(complete=False,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),plan_sha256=sha(P),active='waiting_lock',rows=[],warmups=[],servers=[],runtime_checks=[],diagnostic_runtime_checks=[],numerical_diagnostics=[],main_measurements_complete=False)
child=None;control=D/'control.json';base='http://127.0.0.1:30000'
def save():write(S,s)
def get(endpoint):
 with urllib.request.urlopen(base+endpoint,timeout=5) as f:return json.load(f)
def runtime_check(measurement,diagnostic=False):
 from flow_model_v10_lock_guard import validate_external_guard
 held=validate_external_guard(D,plan['hashes']['research/kda_system/flow_model_v10_lock_guard.py'])
 if 'external_lock_guard' in s:assert held['pid']==s['external_lock_guard']['pid']
 # HTTP completion precedes this read-only check; it opens no OpenMP region.
 path=D/'pool_setup.json'
 setup=json.loads(path.read_text());pid=setup['pid'];rows=[]
 for worker,tid,cpu,count,team in setup['omp_team_mapping']:
  task=Path('/proc')/str(pid)/'task'/str(tid)
  try:
   status=dict(x.split(':',1) for x in (task/'status').read_text().splitlines() if ':' in x)
   mask=status['Cpus_allowed_list'].strip()
   valid=mask==str(cpu)
   rows.append(dict(worker=worker,tid=tid,expected_cpu=cpu,alive=True,actual_mask=mask,valid=valid))
  except (FileNotFoundError,ProcessLookupError,PermissionError) as e:
   rows.append(dict(worker=worker,tid=tid,expected_cpu=cpu,alive=False,valid=False,error=type(e).__name__))
 background=[]
 for pool in setup['pools'].values():
  assert pool['mapping'][0][4]==setup['caller_tid'] and pool['logical0_is_caller']
  for worker,requested,cpu,count,tid in pool['mapping'][1:]:
   task=Path('/proc')/str(pid)/'task'/str(tid)
   try:
    fields=dict(x.split(':',1) for x in (task/'status').read_text().splitlines() if ':' in x)
    mask=fields['Cpus_allowed_list'].strip()
    background.append(dict(worker=worker,tid=tid,cpu=cpu,mask=mask,alive=True,valid=mask==str(cpu)))
   except (FileNotFoundError,ProcessLookupError,PermissionError) as e:background.append(dict(tid=tid,alive=False,valid=False,error=type(e).__name__))
 assert len(background)==7 and len({x['tid'] for x in background})==7
 assert not ({x['tid'] for x in background}&{x['tid'] for x in rows})
 check=dict(measurement=measurement,pid=pid,background_workers=background,diagnostic=diagnostic,complete=len(rows)==64 and all(x['valid'] for x in rows+background),scope='Original cold scheduler OpenMP64 TIDs; read-only /proc masks after cohort HTTP completion; no new parallel team',rows=rows)
 s['diagnostic_runtime_checks' if diagnostic else 'runtime_checks'].append(check)
 with (D/('numerical_runtime_checks.jsonl' if diagnostic else 'runtime_checks.jsonl')).open('a') as file:file.write(json.dumps(check,separators=(',',':'))+'\n')
 if not check['complete']:s['invalid_runtime']=dict(measurement=measurement,reason='A cold-recorded OpenMP64 TID disappeared or changed singleton CPU binding')
 return check
def generate(case,label,measurement,setup_pools=False,diagnostic=False,extra_control=None):
 config=dict(label=label,measurement=measurement,profile=False,geometry=True,setup_pools=setup_pools)
 if extra_control:config.update(extra_control)
 write(control,config)
 names=case['requests'];qs=[payload[n] for n in names]
 assert len({q['output_tokens'] for q in qs})==1
 requested_outputs=config.get('output_tokens',qs[0]['output_tokens'])
 body=dict(rid=[measurement+'_'+n for n in names],input_ids=[q['input_ids'] for q in qs],sampling_params=dict(max_new_tokens=requested_outputs,temperature=0,ignore_eos=True),stream=True)
 req=urllib.request.Request(base+'/generate',data=json.dumps(body,separators=(',',':')).encode(),headers={'Content-Type':'application/json'})
 events=[[] for _ in names];final=[None for _ in names];completed=[None for _ in names];origin=time.perf_counter_ns()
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
  meta=final[i]['meta_info'];assert meta['prompt_tokens']==q['input_tokens'] and meta['completion_tokens']==requested_outputs and meta.get('cached_tokens',0)==0
  out=final[i]['output_ids'];assert len(out)==requested_outputs;delta=events[i][-1]['tokens']-events[i][0]['tokens']
  results.append(dict(request=name,input_tokens=q['input_tokens'],output_tokens=requested_outputs,release_jitter_ms=0,ttft_ms=events[i][0]['ns']/1e6,e2e_ms=completed[i]/1e6,tpot_ms=(events[i][-1]['ns']-events[i][0]['ns'])/1e6/delta if delta else None,completed_from_origin_ms=completed[i]/1e6,output_ids=out,output_sha256=hashlib.sha256(json.dumps(out).encode()).hexdigest(),events=events[i],meta=meta))
 check=runtime_check(measurement,diagnostic=diagnostic)
 row=dict(runtime_valid=check['complete'],runtime_check=check,case=case['case_id'],label=label,measurement=measurement,geometry_enabled=True,profile_enabled=False,submission='single_batched_input_ids_HTTP',offered_cohort_size=len(results),elapsed_ms=max(x['completed_from_origin_ms'] for x in results),requests=results)
 if diagnostic:
  row=dict(runtime_valid=check['complete'],runtime_check=check,case=case['case_id'],label=label,measurement=measurement,timing_claims=False,offered_cohort_size=len(results),requests=[{k:q[k] for k in ['request','input_tokens','output_tokens','output_ids','output_sha256']} for q in results])
 with (D/('numerical_cohorts.jsonl' if diagnostic else 'cohorts.jsonl')).open('a') as f:f.write(json.dumps(row,separators=(',',':'))+'\n')
 return row
def canonical_prefix(records):
 mapping={};signature=[]
 for r in records:
  cores=[]
  for T,H,N,active,lengths,slots in r['kda_geometries']:
   labels=[]
   for slot in slots:
    if slot>=0:
     if slot not in mapping:mapping[slot]=len(mapping)
     labels.append(mapping[slot])
    else:labels.append(slot)
   cores.append([T,H,N,active,lengths,labels])
  signature.append([r.get(k) for k in ['mode','tokens','batch_size','seq_lens_cpu','extend_seq_lens_cpu','extend_prefix_lens_cpu']]+[cores])
 return signature

def stop_server():
 global child
 if child is not None:
  # Kill our own group even if its server parent exited before its workers.
  try:os.killpg(child.pid,signal.SIGTERM)
  except ProcessLookupError:pass
  try:child.wait(timeout=30)
  except subprocess.TimeoutExpired:
   try:os.killpg(child.pid,signal.SIGKILL)
   except ProcessLookupError:pass
   child.wait()
  try:os.killpg(child.pid,signal.SIGKILL)
  except ProcessLookupError:pass
 child=None
def interrupted(sig,frame):
 if child and child.poll() is None:
  try:os.killpg(child.pid,signal.SIGTERM)
  except ProcessLookupError:pass
 raise KeyboardInterrupt('Campaign interrupted; partial data retained')
signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
def analyze():
 subprocess.run([sys.executable,str(C/'flow_model_v10_analyze.py')],cwd=R,env={**os.environ,'LD_PRELOAD':''},check=True)
save()
try:
 from flow_model_v10_lock_guard import externally_guarded,validate_external_guard
 assert os.environ.get('AMX_FLOW_EXTERNAL_GUARD')=='1', 'Wrapper-owned guard required'
 guard_hash=plan['hashes']['research/kda_system/flow_model_v10_lock_guard.py']
 with externally_guarded(D,guard_hash) as guard:
  s['external_lock_guard']=dict(pid=guard['pid'],start_ticks=guard['start_ticks'],helper_sha256=guard_hash,ready_sha256=sha(D/'lock_guard/ready.json'));save()
  # Parent has already recorded and paused only its authorized standby services.
  before=json.loads((D/'service_before.json').read_text());paused=json.loads((D/'service_paused.json').read_text());by_name={x['name']:x for x in paused}
  for x in before:
   y=by_name[x['name']];assert x['state']['Pid']==y['state']['Pid'] and x['cpus']==y['cpus']
   if x['name'] in ['/amx-kimi-linear','/amx-sglang'] and y['state']['Running']:assert y['state']['Paused']
  from balanced_affinity import configure,verify
  cpus=configure(64)
  import torch
  torch.set_num_threads(64);torch.set_num_interop_threads(1);s['launch_affinity']=verify(64,cpus);os.sched_setaffinity(0,cpus);save()
  receipt=json.loads((R/'reports/kimi_linear_e2e/model_receipt.json').read_text());assert receipt['complete'] and receipt['revision']==plan['model_revision']
  for name,x in receipt['files'].items():assert (R/'models/Kimi-Linear-48B-A3B-Instruct'/name).stat().st_size==x['size']
  # Fail if another server already occupies the research port; never stop it.
  try:info=get('/get_model_info')
  except Exception:info=None
  assert info is None,'Port30000 is already serving; no process was changed'
  cases={c['case_id']:c for c in plan['cases']};affinity_path=D/'affinity.json'
  s['container_receipts']=dict(before=before,paused=paused)
  s['service_before_sha256']=sha(D/'service_before.json')
  s['service_paused_sha256']=sha(D/'service_paused.json')
  env={**os.environ,'LD_PRELOAD':'','PYTHONPATH':str(D/'plugin'),'AMX_KIMI_CPU_PLUGIN':'1','AMX_KIMI_KDA_VARIANT':'baseline','OMP_PROC_BIND':'false','SGLANG_CPU_OMP_THREADS_BIND':','.join(map(str,cpus)),'OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','AMX_KIMI_AFFINITY_PATH':str(affinity_path),'AMX_DIAG_CONTROL':str(control),'AMX_DIAG_PROFILE':str(D/'profile_r0.jsonl'),'AMX_REVALIDATION_GEOMETRY':str(D/'geometry_r0.jsonl'),'AMX_FLOW_POOL_SETUP':str(D/'pool_setup.json'),'AMX_NUMERICAL_GEOMETRY':str(D/'numerical_geometry.jsonl'),'SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION':'false','SGLANG_DIAG_BYPASS_HEALTH_GENERATE':'1'}
  # Keep allocation for the dedicated pool; SGinit binds OpenMP workers.
  # Disable automatic master binding before multiprocessing spawn/libnuma init.
  assert env['OMP_PROC_BIND']=='false' and env['OMP_WAIT_POLICY']=='PASSIVE'
  assert env['OMP_PLACES']==','.join('{'+str(c)+'}' for c in cpus)
  for key in ['AMX_KIMI_CAPTURE_PATH','AMX_KIMI_PROFILE_PATH','MALLOC_MMAP_THRESHOLD_','MALLOC_TRIM_THRESHOLD_']:env.pop(key,None)
  command=[sys.executable]+plan['original_command'][1:]
  write(control,dict(label='fixed_A',measurement='loading',profile=False,geometry=True))
  s['active']=dict(phase='loading_model');save();load_start=time.perf_counter_ns()
  with (D/'server.log').open('w') as log:
   child=subprocess.Popen(command,cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   launch=dict(pid=child.pid,command=command,environment={k:v for k,v in env.items() if k.startswith(('AMX_','OMP_','MKL_','SGLANG_')) or k=='LD_PRELOAD'})
   s['servers'].append(launch);save();deadline=time.monotonic()+900
   while True:
    if child.poll() is not None:raise RuntimeError('Server exited before readiness:'+str(child.returncode))
    try:
     info=get('/get_model_info');server=get('/server_info')
     assert info['model_type']=='kimi_linear' and not info['has_image_understanding'] and server['device']=='cpu' and server['max_running_requests']==8 and server['disable_radix_cache']
     launch.update(model_info=info,server_info=server,load_to_ready_ms=(time.perf_counter_ns()-load_start)/1e6);break
    except Exception:
     assert time.monotonic()<deadline,'Readiness timeout';time.sleep(5)
   for index,label in enumerate(plan['labels']):
    s['active']=dict(phase='warmup',label=label);save()
    row=generate(dict(case_id='warmup1024',requests=[plan['warmup_request']]),label,'warmup_'+label,setup_pools=index==0)
    s['warmups'].append(row);save();assert row['runtime_valid'], 'Warmup changed the bound OpenMP64 team'
   affinity=json.loads(affinity_path.read_text())
   assert affinity['complete'] and sorted(affinity['worker_cpus'])==sorted(cpus) and all(x==1 for x in affinity['worker_affinity_counts'])
   warm_records=[json.loads(x) for x in (D/'geometry_r0.jsonl').read_text().splitlines() if json.loads(x)['measurement'].startswith('warmup_')]
   branch_checks=[]
   for r in warm_records:
    assert r['kda_calls']==20
    for call in r['kda_call_records']:
     b=call['branch'];assert b['gate_branch']=='softplus' and b['A_log_present'] and b['dt_bias_present'] and b['lower_bound'] is None and b['beta_is_raw']
     if r['label'] in ('materialization','flow'):assert call['gate_ownership']['materialized'] and call['gate_ownership']['activated_gate_storage_distinct']
     branch_checks.append(dict(label=r['label'],mode=r['mode'],tokens=r['tokens'],raw_gate=call['raw_gate'],branch=b,ownership=call['gate_ownership']))
   assert len(warm_records)==128 and len(branch_checks)==2560
   write(D/'WARM_BRANCH_GATE.json',dict(complete=True,before_main_timing=True,expected_branch='softplus',actual_calls=len(branch_checks),checks=branch_checks))
   s['warm_branch_gate_complete']=True;save()
   launch['scheduler_affinity']=affinity
   setup=json.loads((D/'pool_setup.json').read_text());assert setup['pid']==affinity['pid']
   assert setup['caller_cpu'] in cpus and set(setup['caller_affinity'])<=set(cpus)
   for workers in [8]:
    mapping=setup['pools'][str(workers)]['mapping']
    assert sorted(x[2] for x in mapping)==sorted(cpus[:workers]) and all(x[1]==x[2] and x[3]==1 for x in mapping)
   assert all(setup['pools'][str(w)]['mapping'][0][4]==setup['caller_tid'] and setup['pools'][str(w)]['background_workers']==w-1 for w in [8])
   launch['pool_setup']=setup
   maps=Path('/proc/'+str(affinity['pid'])+'/maps').read_text()
   libs=sorted({x.split()[-1] for x in maps.splitlines() if any(t in x for t in ['libgomp','libiomp','libjemalloc','libtcmalloc'])})
   assert len([x for x in libs if 'libgomp' in x])==1;launch['runtime_libraries']=libs;save()
   for rep,order in enumerate(plan['orders']):
    verify_sources()
    for item in order:
     s['active']=dict(phase='measurement',**item);save()
     row=generate(cases[item['case']],item['label'],f"main_{item['case']}_r{rep}_{item['label']}")
     row['rep']=rep;s['rows'].append(row);save();assert row['runtime_valid'], 'Measured cohort changed the bound OpenMP64 team'
     print('FLOW MODEL',len(s['rows']),'/'+str(plan['expected_cohorts']),item,'E2E',[round(q['e2e_ms'],2) for q in row['requests']],flush=True)
     if len(s['rows'])%4==0:analyze()
   assert len(s['rows'])==plan['expected_cohorts'] and len(s['runtime_checks'])==plan['expected_cohorts']+4 and len(s['warmups'])==4
   analysis=json.loads((D/'analysis.json').read_text())
   assert analysis['completed_cohorts']==plan['expected_cohorts'] and analysis['complete_groups']==len(plan['cases'])*plan['temporal_rounds'] and all(x['outputs_equal'] and x['execution_geometry_equal'] for x in analysis['output_checks'])
   s['main_measurements_complete']=True;save()
   (D/'main_analysis_frozen.json').write_bytes((D/'analysis.json').read_bytes())
   main_receipt=dict(complete=True,main_cohorts=plan['expected_cohorts'],main_requests=plan['expected_requests'],warmup_cohorts=4,runtime_checks=plan['expected_cohorts']+4,
                     plan_sha256=sha(P),analysis_sha256=sha(D/'main_analysis_frozen.json'),
                     outputs_and_geometry_equal=True,scope='Main four-arm cohorts and warmups complete; subsequent numerical diagnostics excluded')
   write(D/'MAIN_MEASUREMENT_RECEIPT.json',main_receipt)
   for case_id in ['M_B1','M_B4_ragged']:
    measurement='numerical_'+case_id+'_post_main'
    s['active']=dict(phase='post_main_numerical',measurement=measurement);save()
    checked=generate(cases[case_id],'flow',measurement,diagnostic=True,extra_control=dict(numerical_check=True,output_tokens=2))
    assert checked['runtime_valid'] and not checked['timing_claims']
    reference=next(r for r in reversed(s['rows']) if r['case']==case_id and r['label']=='fixed_A')
    assert {q['request']:q['output_ids'] for q in checked['requests']}=={q['request']:q['output_ids'][:2] for q in reference['requests']}
    actual=[json.loads(x) for x in (D/'numerical_geometry.jsonl').read_text().splitlines() if json.loads(x)['measurement']==measurement]
    originals=[json.loads(x) for x in (D/'geometry_r0.jsonl').read_text().splitlines() if json.loads(x)['measurement']==reference['measurement']]
    assert len(actual)==(2 if case_id=='M_B1' else 3)
    assert canonical_prefix(actual)==canonical_prefix(originals[:len(actual)]), 'Numerical diagnostic changed model geometry'
    for record in actual:
     assert record['timing_claims'] is False and record['kda_calls']==20
     assert not {'model_forward_ns','kda_core_ns','kda_prepare_ns'}&record.keys()
     for call in record['kda_call_records']:
      assert call['numerical_check']['complete'] and all(call['numerical_check'][k] for k in ['gate_bitwise','beta_bitwise','output_bitwise','full_state_pool_bitwise','caller_inputs_unchanged','reference_before_actual_state_write'])
      assert not {'core_ns','preparation_ns','wrapper_return_ns','core_begin_ns','core_end_ns','preparation_begin_ns'}&call.keys()
    checked['main_baseline_measurement']=reference['measurement'];checked['outputs2_equal_to_main_prefix']=True;checked['canonical_geometry_prefix_equal']=True
    s['numerical_diagnostics'].append(checked);save()
   assert len(s['diagnostic_runtime_checks'])==len(s['numerical_diagnostics'])==2

  stop_server()
  assert len(s['rows'])==plan['expected_cohorts']
  s.update(complete=True,active=None,finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());save();analyze()
finally:
 try:stop_server()
 finally:
  if not s['complete']:s['error']='Campaign aborted; partial data retained';save()
print('FLOW MODEL V10 CAMPAIGN COMPLETE: one load;',plan['expected_cohorts'],'main cohorts +2 untimed numerical diagnostics',flush=True)
