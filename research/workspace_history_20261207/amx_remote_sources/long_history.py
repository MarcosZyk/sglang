"""Continuation/drift over operator histories, not full K3 contexts or SLOs."""
from pathlib import Path
import os,json,time,math,statistics
assert Path('/.dockerenv').exists()
os.sched_setaffinity(0,range(32,48));os.environ['OMP_NUM_THREADS']='16'
import torch
torch.set_num_threads(16);torch.set_num_interop_threads(1);torch.set_grad_enabled(False);torch.ops.load_library('/workspace/.cache/torch_extensions/kda_system/kda_system.so');r=Path('/workspace/reports/kda_system');rows=[]
def error(x,y):
 d=x.float()-y.float();return {'normalized_rms':float(d.square().mean().sqrt()/y.float().square().mean().sqrt().clamp_min(1e-12)),'max_abs':float(d.abs().max()),'finite':bool(x.isfinite().all())}
native=torch.load('/workspace/.cache/kda_trained/traces/two_images_one_request.pt',weights_only=True)
for kind in ['trained_image_replay','slow_synthetic','mixed_synthetic']:
 for history in [131072,262144]:
  H=96;D=128;C=32;B=1024;ref=torch.zeros(1,H,D,D);cand=ref.clone();idx=torch.tensor([0],dtype=torch.int32);cu=torch.tensor([0,B],dtype=torch.int32);checks=[];latencies=[];generator=torch.Generator().manual_seed(18328)
  def make(T):
   if kind=='trained_image_replay':
    reps=math.ceil(T/native['q'].shape[0]);return tuple(native[key].repeat((reps,)+(1,)*(native[key].ndim-1))[:T].contiguous() for key in ['q','k','v','g','beta'])
   q=torch.randn(T,H,D,generator=generator,dtype=torch.bfloat16);k=torch.randn(q.shape,generator=generator,dtype=torch.bfloat16);v=torch.randn(q.shape,generator=generator,dtype=torch.bfloat16)*.1;g=-torch.rand(T,H,D,generator=generator)*1e-5
   if kind=='mixed_synthetic':g[:,:,32:]=-torch.rand(T,H,D-32,generator=generator)*5
   b=torch.rand(T,H,generator=generator);return q,k,v,g,b
  for start in range(0,history,B):
   q,k,v,g,b=make(B);t=time.perf_counter_ns();ro,_=torch.ops.kda_system.forward(q,k,v,g,b,ref,idx,cu,C,1);ref_ms=(time.perf_counter_ns()-t)/1e6;t=time.perf_counter_ns();co,_=torch.ops.kda_system.forward(q,k,v,g,b,cand,idx,cu,C,7);candidate_ms=(time.perf_counter_ns()-t)/1e6
   if (start+B)%32768==0 or start==0:
    state_err=error(cand,ref);out_err=error(co,ro);assert state_err['finite'] and out_err['finite'] and state_err['normalized_rms']<.02 and out_err['normalized_rms']<.02,(kind,history,start,state_err,out_err)
    checks.append({'tokens':start+B,'state':state_err,'output':out_err});latencies.append({'tokens':start+B,'fp32_control_ms':ref_ms,'candidate_ms':candidate_ms})
  for output in [512,1024]:
   q,k,v,g,b=make(output);cu2=torch.tensor([0,output],dtype=torch.int32);rpool=ref.clone();cpool=cand.clone();t=time.perf_counter_ns();ro,_=torch.ops.kda_system.forward(q,k,v,g,b,rpool,idx,cu2,C,1);rms=(time.perf_counter_ns()-t)/1e6;t=time.perf_counter_ns();co,_=torch.ops.kda_system.forward(q,k,v,g,b,cpool,idx,cu2,C,7);cms=(time.perf_counter_ns()-t)/1e6;out_err=error(co,ro);state_err=error(cpool,rpool);assert state_err['finite'] and out_err['finite'] and max(state_err['normalized_rms'],out_err['normalized_rms'])<.02
   rows.append({'kind':kind,'history':history,'append_tokens':output,'heads':H,'state_bytes':cand.numel()*cand.element_size(),'checks':checks,'history_samples':latencies,'append_output':out_err,'append_state':state_err,'diagnostic_ms':{'fp32':rms,'candidate':cms}})
  for steps in [512,1024]:
   rpool=ref.clone();cpool=cand.clone();times=[];output_errors=[];cu1=torch.tensor([0,1],dtype=torch.int32)
   q,k,v,g,b=make(steps)
   for j in range(steps):
    inp=tuple(z[j:j+1].contiguous() for z in [q,k,v,g,b]);ro,_=torch.ops.kda_system.forward(*inp,rpool,idx,cu1,32,2);t=time.perf_counter_ns();co,_=torch.ops.kda_system.forward(*inp,cpool,idx,cu1,32,7);times.append((time.perf_counter_ns()-t)/1e6)
    if (j+1)%128==0:output_errors.append(error(co,ro))
   state_err=error(cpool,rpool);assert state_err['finite'] and state_err['normalized_rms']<.02 and all(x['finite'] and x['normalized_rms']<.02 for x in output_errors)
   rows.append({'kind':kind,'history':history,'decode_steps':steps,'heads':H,'state_bytes':cpool.numel()*cpool.element_size(),'decode_output_checks':output_errors,'decode_state':state_err,'diagnostic_decode_ms':{'total':sum(times),'median_per_step':statistics.median(times)},'scope':'512/1024 one-token operator calls fed fixed recorded/synthetic inputs; no autoregressive text generation, projection or other model layers'})
  (r/'long_history.json').write_text(json.dumps({'complete':False,'rows':rows},indent=2)+'\n');print(kind,history,'passed',flush=True)
(r/'long_history.json').write_text(json.dumps({'complete':True,'rows':rows,'reference':'Previously FP64-validated FP32 chunk implementation, C32; long-run comparison is not an FP64 oracle','scope':'KDA operator alone, fixed 6MiB/head-group state, recurrent histories; replayed image traces or synthetic stress. No growing MLA state, full-model memory, autoregressive output generation, task quality or serving SLO.'},indent=2)+'\n')
