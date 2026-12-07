"""Open-loop queued complete-layer prefill service, not full VLM generation.
Uses native trained image/text captures; image front end and networking excluded.
A producer thread releases requests on the fixed schedule while inference runs.
"""
from pathlib import Path
import argparse,os
assert Path('/.dockerenv').exists()
from balanced_affinity import configure,verify
p=argparse.ArgumentParser();p.add_argument('--rep',type=int,required=True);a=p.parse_args();cpus=configure(64)
import hashlib,json,queue,random,statistics,threading,time,torch
from servegen_native import ROOT,OUT,LayerRuntime,H,D
torch.set_num_threads(64);torch.set_num_interop_threads(1);torch.set_grad_enabled(False);affinity=verify(64,cpus);runtime=LayerRuntime();capture=json.loads((OUT/'native_capture.json').read_text());assert capture['complete'];validation=json.loads((OUT/'native_validation.json').read_text());assert validation['complete'];payloads={r['name']:r for r in json.loads((OUT/'payloads.json').read_text())['rows']};requests=[]
for r in capture['rows']:
 if r['kind']!='chronological_first16':continue
 path=ROOT/r['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256'];x=torch.load(path,weights_only=True);requests.append(dict(name=r['name'],hidden=x['hidden'],payload=payloads[r['name']]))
requests.sort(key=lambda r:(r['payload']['source']['timestamp_s'],r['payload']['source']['request_id']));assert len(requests)==16
# Separate capacity calibration: same fixed batch geometry, earlier kernel only.
calibration=[]
for _ in range(3):
 group=requests[:4];lengths=[len(r['hidden']) for r in group];hidden=torch.cat([r['hidden'] for r in group]);cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32);idx=torch.arange(4,dtype=torch.int32);pool=torch.zeros(5,H,D,D);start=time.perf_counter_ns();runtime.forward(hidden,cu,pool,idx,optimized=False);calibration.append((time.perf_counter_ns()-start)/1e9)
reference_qps=4/statistics.median(calibration);jobs=[(b,l,v) for b in [1,4,8] for l in [.5,1,2] for v in ['baseline','optimized']];random.Random(44825+a.rep).shuffle(jobs);results=[]
result=dict(complete=False,rep=a.rep,cores=64,affinity=affinity,rows=results,reference_qps=reference_qps,calibration_seconds=calibration,capture_sha256=hashlib.sha256((OUT/'native_capture.json').read_bytes()).hexdigest(),worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scope='Measured open-loop queued complete trained K3 layer0 prefill prototype. Native image/text captures from16 chronological ServeGen reconstructed requests. Front-end image processing/vision, HTTP, other decoder layers, generated outputs and SGLang scheduler excluded. p95/p99 are empirical quantiles of16 requests, not stable production tail estimates. Prefix cache disabled; no dropped/time-clipped requests.')
for batch_cap,load,variant in jobs:
 qps=reference_qps*load;ts=[r['payload']['source']['timestamp_s'] for r in requests];span=ts[-1]-ts[0];assert span>0;scale=(len(ts)-1)/span/qps;offsets=[(t-ts[0])*scale for t in ts];inbox=queue.Queue();events=[];batches=[];epoch=time.perf_counter_ns()+50_000_000
 def release():
  for i,offset in enumerate(offsets):
   target=epoch+round(offset*1e9);remaining=(target-time.perf_counter_ns())/1e9
   if remaining>0:time.sleep(remaining)
   inbox.put((i,target,time.perf_counter_ns()))
  inbox.put(None)
 producer=threading.Thread(target=release,daemon=True);producer.start();finished=0;done=False
 while finished<len(requests):
  first=inbox.get();assert first is not None;members=[first]
  while len(members)<batch_cap:
   try:item=inbox.get_nowait()
   except queue.Empty:break
   if item is None:done=True;break
   members.append(item)
  service_start=time.perf_counter_ns();group=[requests[i] for i,_,_ in members];lengths=[len(r['hidden']) for r in group];hidden=torch.cat([r['hidden'] for r in group]);B=len(group);cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32);idx=torch.arange(B,dtype=torch.int32);pool=torch.zeros(B+1,H,D,D);out=runtime.forward(hidden,cu,pool,idx,optimized=variant=='optimized');end=time.perf_counter_ns();assert bool(out[0].isfinite().all()) and bool(pool[B].count_nonzero()==0)
  bid=len(batches);batches.append(dict(batch_id=bid,request_indices=[i for i,_,_ in members],lengths=lengths,actual_batch=B,service_ms=(end-service_start)/1e6,phases_ms=out[3]))
  for i,offered,released in members:
   r=requests[i];source=r['payload']['source'];events.append(dict(request_index=i,source_request_id=source['request_id'],category=source['category'],source_input_tokens=source['total_input_tokens'],source_requested_output_tokens=source['output_tokens'],native_input_tokens=len(r['hidden']),native_image_fraction=r['payload']['native_image_fraction'],batch_id=bid,scheduled_arrival_ms=(offered-epoch)/1e6,observed_release_ms=(released-epoch)/1e6,release_jitter_ms=(released-offered)/1e6,service_start_ms=(service_start-epoch)/1e6,completion_ms=(end-epoch)/1e6,queue_ms=(service_start-released)/1e6,prefill_response_ms=(end-released)/1e6,scheduled_response_ms=(end-offered)/1e6))
  finished+=B
 producer.join();events.sort(key=lambda r:r['request_index']);assert len(events)==16;duration=(max(e['completion_ms'] for e in events)-min(e['observed_release_ms'] for e in events))/1000;results.append(dict(batch_cap=batch_cap,load_multiplier=load,offered_qps=qps,variant=variant,events=events,batches=batches,completed=finished,dropped=0,drain_duration_s=duration,completed_qps=finished/duration))
 (OUT/f'prefill_service_r{a.rep}.json').write_text(json.dumps(result,indent=2)+'\n');print('PREFILL SERVICE',a.rep,batch_cap,load,variant,'p50',statistics.median(e['prefill_response_ms'] for e in events),'batches',[b['actual_batch'] for b in batches],flush=True)
result['complete']=True;(OUT/f'prefill_service_r{a.rep}.json').write_text(json.dumps(result,indent=2)+'\n')
