"""Streaming complete-model latency, offered cohorts and open-loop TEXT replay.

All failures and timestamps are retained. Image source memberships are descriptive:
this endpoint receives token IDs, never images. No main timing enables profiling.
"""
from pathlib import Path
import argparse, concurrent.futures, hashlib, json, random, threading, time, urllib.error, urllib.request
assert Path('/.dockerenv').exists()
ROOT=Path('/workspace');OUT=ROOT/'reports/servegen_evaluation/a3b'
p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--stage',choices=['pilot','main','scaling','arrivals'],required=True);p.add_argument('--rep',type=int,default=0);p.add_argument('--wait',action='store_true');a=p.parse_args()
planpath=OUT/'plan.json';plan=json.loads(planpath.read_text());requests=json.loads((OUT/'requests.json').read_text());plan_sha=hashlib.sha256(planpath.read_bytes()).hexdigest()
assert hashlib.sha256((OUT/'requests.json').read_bytes()).hexdigest()==plan['requests_sha256']
launchpath=OUT/(a.tag+'_launch.json');launch_deadline=time.monotonic()+120
while not launchpath.exists():
 if not a.wait or time.monotonic()>launch_deadline:raise RuntimeError('Benchmark launcher did not produce a receipt')
 time.sleep(.5)
launch=json.loads(launchpath.read_text());assert not launch.get('profiling_enabled') or a.stage=='pilot'
base='http://127.0.0.1:30000';path=OUT/(a.tag+'_'+a.stage+'.json');assert not path.exists(),'Receipt exists; use a new tag/stage rather than overwrite raw measurements'
record=dict(complete=False,tag=a.tag,stage=a.stage,rep=a.rep,variant=launch['variant'],cores=launch['cores'],plan_sha256=plan_sha,launch_sha256=hashlib.sha256(launchpath.read_bytes()).hexdigest(),client_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),started_unix=time.time(),rows=[],errors=[],boundaries=plan['boundaries'])
def save():
 temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n');temporary.replace(path)
def get(endpoint):
 with urllib.request.urlopen(base+endpoint,timeout=5) as r:return json.load(r)
save();deadline=time.monotonic()+1800
while True:
 current_launch=json.loads(launchpath.read_text())
 if 'exit_code' in current_launch:
  record['errors'].append(dict(error='Benchmark server exited before readiness',exit_code=current_launch['exit_code']));save();raise RuntimeError('Benchmark server exited before readiness: '+str(current_launch['exit_code']))
 try:
  info=get('/get_model_info');server=get('/server_info')
  assert info['model_type']=='kimi_linear' and not info['has_image_understanding']
  assert server['max_running_requests']==8 and server['disable_radix_cache'] and server['device']=='cpu'
  with urllib.request.urlopen(base+'/health',timeout=5) as r:assert r.status==200
  record['model_info']=info;record['server_info']=server;break
 except Exception:
  if not a.wait or time.monotonic()>deadline:raise
  time.sleep(5)

def stream(name,origin,scheduled):
 reqdata=requests[name];start=time.perf_counter();payload=dict(rid=f'{a.tag}_{a.stage}_{name}_{time.time_ns()}',input_ids=reqdata['input_ids'],sampling_params=dict(max_new_tokens=reqdata['output_tokens'],temperature=0,ignore_eos=True),stream=True)
 req=urllib.request.Request(base+'/generate',data=json.dumps(payload,separators=(',',':')).encode(),headers={'Content-Type':'application/json'})
 events=[];first=None;last=None;prev=0;final=None
 with urllib.request.urlopen(req,timeout=1800) as response:
  for raw in response:
   if not raw.startswith(b'data:'):continue
   data=raw[5:].strip()
   if data==b'[DONE]':break
   event=json.loads(data);now=time.perf_counter()
   if 'error' in event:raise RuntimeError(json.dumps(event['error']))
   count=event.get('meta_info',{}).get('completion_tokens',0)
   if count>prev:
    if first is None:first=now
    last=now;prev=count;events.append(dict(elapsed_ms=1000*(now-start),completion_tokens=count))
   final=event
 end=time.perf_counter();assert first is not None and final is not None
 meta=final['meta_info'];assert meta['prompt_tokens']==reqdata['input_tokens'] and meta['completion_tokens']==reqdata['output_tokens'],meta
 assert meta.get('cached_tokens',0)==0,'Prefix/snapshot reuse violates fixed controls'
 ids=final.get('output_ids');assert ids is not None and len(ids)==reqdata['output_tokens']
 return dict(request_id=name,prompt_sha256=reqdata['prompt_sha256'],source=reqdata['source'],input_tokens=reqdata['input_tokens'],requested_output_tokens=reqdata['output_tokens'],actual_output_tokens=meta['completion_tokens'],scheduled_ms=1000*(scheduled-origin),released_ms=1000*(start-origin),completed_ms=1000*(end-origin),release_jitter_ms=1000*(start-scheduled),ttft_ms=1000*(first-start),scheduled_ttft_ms=1000*(first-scheduled),e2e_ms=1000*(end-start),scheduled_e2e_ms=1000*(end-scheduled),tpot_ms=None if len(events)<2 or prev<=events[0]['completion_tokens'] else 1000*(last-first)/(prev-events[0]['completion_tokens']),first_event_completion_tokens=events[0]['completion_tokens'],output_ids=ids,output_ids_sha256=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest(),generated_text=final.get('text',''),meta_info=meta,token_events=events)

try:
 # Warmup is retained, excluded from all measured case aggregates.
 warm_name=plan['pilot_cases'][0]['requests'][0];origin=time.perf_counter();record['warmup']=stream(warm_name,origin,origin)
 affinitypath=OUT/(a.tag+'_scheduler_affinity.json');affinity=json.loads(affinitypath.read_text());assert affinity['complete']
 assert sorted(affinity['worker_cpus'])==sorted(launch['affinity']['requested_order'])
 record['scheduler_affinity']=affinity;record['warmup_complete_unix']=time.time();save()
 if a.stage!='arrivals':
  cases=plan['pilot_cases'] if a.stage=='pilot' else [c for c in plan['cases'] if a.stage=='main' or c['case_id'] in plan['scaling_cases']]
  random.Random(plan['seed']+a.rep).shuffle(cases)
  for repeat in range(2 if a.stage=='pilot' else 1):
   for case in cases:
    origin=time.perf_counter()+.05
    def send(name):
     time.sleep(max(0,origin-time.perf_counter()));return stream(name,origin,origin)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(case['requests'])) as pool:
     futures=[pool.submit(send,n) for n in case['requests']];results=[];errors=[]
     for i,f in enumerate(futures):
      try:results.append(f.result())
      except Exception as e:errors.append(dict(request_id=case['requests'][i],error=repr(e)))
    duration=max((r['completed_ms'] for r in results),default=0)/1000
    row=dict(case_id=case['case_id'],family=case['family'],repeat=repeat,offered_cohort_size=len(case['requests']),failed_requests=errors,actual_scheduler_batch='Not inferred from offered cohort; see separate scheduler diagnostics',elapsed_ms=1000*duration,completed_qps=len(results)/duration if duration else 0,output_tokens_per_s=sum(r['actual_output_tokens'] for r in results)/duration if duration else 0,requests=results)
    record['rows'].append(row);record['errors'].extend(errors);save()
    if errors:raise RuntimeError('Cohort failures retained; campaign is incomplete')
    print('A3B',a.tag,a.stage,case['case_id'],'TTFT ms', [round(r['ttft_ms'],2) for r in results],'E2E ms',[round(r['e2e_ms'],2) for r in results],flush=True)
 else:
  refpath=OUT/'arrival_reference.json'
  if not refpath.exists():
   assert launch['variant']=='baseline' and launch['cores']==64 and a.rep==0,'Baseline64 rep0 must freeze arrival reference before other runs'
   calibration=[]
   for r in plan['chronological_stream'][:4]:
    origin=time.perf_counter();calibration.append(stream(r['request'],origin,origin))
   ref=dict(complete=True,plan_sha256=plan_sha,reference_qps=4/sum(r['e2e_ms']/1000 for r in calibration),calibration=calibration,tag=a.tag,scope='Capacity normalization measured once from four serial baseline requests. Same absolute arrivals reused in every comparison; not a production SLO or arrival-rate estimate')
   refpath.write_text(json.dumps(ref,indent=2)+'\n')
  ref=json.loads(refpath.read_text());assert ref['plan_sha256']==plan_sha and ref['complete'];record['reference']=ref
  schedules=plan['chronological_stream'];span=schedules[-1]['timestamp_s']-schedules[0]['timestamp_s'];assert span>0
  for load in plan['arrival_load_multipliers']:
   qps=ref['reference_qps']*load;scale=(len(schedules)-1)/(span*qps);origin=time.perf_counter()+1
   def send(item):
    scheduled=origin+(item['timestamp_s']-schedules[0]['timestamp_s'])*scale
    time.sleep(max(0,scheduled-time.perf_counter()));return stream(item['request'],origin,scheduled)
   # All requests get independent workers immediately; completion does not gate release.
   with concurrent.futures.ThreadPoolExecutor(max_workers=len(schedules)) as pool:
    futures=[pool.submit(send,item) for item in schedules];results=[];errors=[]
    for i,f in enumerate(futures):
     try:results.append(f.result())
     except Exception as e:errors.append(dict(request_id=schedules[i]['request'],error=repr(e)))
   duration=max((r['completed_ms'] for r in results),default=0)/1000
   row=dict(case_id=f'arrivals_load{load}',family='open_loop_text_geometry',load_multiplier=load,offered_qps=qps,arrival_interval_scale=scale,offered_requests=len(schedules),completed_requests=len(results),failed_requests=errors,completed_qps=len(results)/duration if duration else 0,output_tokens_per_s=sum(r['actual_output_tokens'] for r in results)/duration if duration else 0,elapsed_ms=1000*duration,requests=results)
   record['rows'].append(row);record['errors'].extend(errors);save()
   if errors:raise RuntimeError('Arrival failures retained; campaign is incomplete')
   print('A3B ARRIVALS',a.tag,'LOAD',load,'COMPLETE',len(results),'ELAPSED ms',row['elapsed_ms'],flush=True)
 record['complete']=True;record['finished_unix']=time.time();save()
except Exception as e:
 record['errors'].append(dict(error=repr(e),stage=a.stage));save();raise
print('A3B COMPLETE',a.tag,a.stage,flush=True)
