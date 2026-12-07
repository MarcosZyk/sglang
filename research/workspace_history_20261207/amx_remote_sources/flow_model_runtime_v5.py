"""Isolated full-model KDA flow integration; operand/state preparation is shared.
The reference arm includes all common fixes. Version5 keeps pooled one-token
B1/B2/B3 recurrence and weighted ragged prefill. Actual B4 decode uses reference:
model v4 showed stable pool16 regression, reproduced by predecessor controls.
The frozen v4 source and its measurements remain unchanged.
"""
from pathlib import Path
import json, os, time, torch
import sglang_adapter_optimality as adapter

VARIANT=os.environ.get('AMX_KIMI_KDA_VARIANT','baseline')
if VARIANT not in ('baseline','flow'):raise ValueError('Unknown KDA variant')
PROFILE=os.environ.get('AMX_KIMI_PROFILE_PATH')
CAPTURE=os.environ.get('AMX_KIMI_CAPTURE_PATH')
_captured_shapes=set()
_affinity_checked=False


def check_serving_affinity():
 global _affinity_checked
 path=os.environ.get('AMX_KIMI_AFFINITY_PATH')
 if not path or _affinity_checked:return
 import ctypes
 requested=[int(c) for c in os.environ['SGLANG_CPU_OMP_THREADS_BIND'].split(',')]
 assert len(set(requested))==len(requested)
 n=len(requested)
 lib=ctypes.CDLL('/workspace/.cache/affinity_probe/probe.so')
 def probe():
  cpus=(ctypes.c_int*n)();counts=(ctypes.c_int*n)();lib.probe(cpus,counts,ctypes.c_int(n))
  return dict(worker_cpus=list(cpus),worker_affinity_counts=list(counts),torch_threads=torch.get_num_threads())
 def valid(r):return sorted(r['worker_cpus'])==sorted(requested) and all(c==1 for c in r['worker_affinity_counts']) and r['torch_threads']==n
 before=probe();recovery=not valid(before)
 if recovery:
  # Model loading can change the worker pool. Re-establish the same requested
  # binding before warmup/KDA timing, then enforce the original exact check.
  os.sched_setaffinity(0,requested)
  torch.set_num_threads(n)
  torch.ops.sgl_kernel.init_cpu_threads_env(','.join(map(str,requested)))
 after=probe() if recovery else before
 accepted=valid(after)
 receipt=dict(complete=accepted,pid=os.getpid(),requested=requested,**after,
              recovery_applied=recovery,before_recovery=before,
              scope='One-time in-scheduler binding enforcement before KDA execution; warmup excluded from request timings. Pre-recovery diagnostics retained; exact core/count validation remains mandatory.')
 target=Path(path);temporary=target.with_suffix('.tmp');temporary.write_text(json.dumps(receipt,indent=2)+'\n');temporary.replace(target)
 if not accepted:raise RuntimeError('In-scheduler OpenMP affinity rejected after recovery: '+str(receipt))
 _affinity_checked=True


def execute(q,k,v,g,beta,*,states,indices,cu,A_log=None,dt_bias=None,
            lower_bound=None,beta_is_raw=False,scale=None,chunk=32,mode=7,**kwargs):
 global _captured_shapes
 adapter._reject(kwargs)
 check_serving_affinity()
 start=time.perf_counter_ns()
 if q.device.type!='cpu' or q.ndim!=4 or q.shape[0]!=1 or q.shape[-1]!=128 or q.dtype!=torch.bfloat16:
  raise ValueError('CPU packed BF16 [1,T,H,128] required')
 if k.shape!=q.shape or v.shape!=q.shape or k.dtype!=q.dtype or v.dtype!=q.dtype:
  raise ValueError('QKV shapes/dtypes must match')
 if cu is None:raise ValueError('Explicit sequence boundaries required')
 if scale is not None and scale!=128**-.5:raise NotImplementedError('Native default query scale only')
 T,H=q.shape[1:3];gate=g.float().reshape(1,T,H,128)
 if A_log is not None:
  if A_log.numel()!=H:raise ValueError('A_log shape')
  if dt_bias is not None:
   if dt_bias.numel()!=H*128:raise ValueError('dt_bias shape')
   gate=gate+dt_bias.float().reshape(1,1,H,128)
  factor=A_log.float().reshape(1,1,H,1).exp()
  if lower_bound is not None:
   if not -5<=lower_bound<0:raise ValueError('Invalid safe-gate bound')
   gate=lower_bound*torch.sigmoid(factor*gate)
  else:gate=-factor*torch.nn.functional.softplus(gate)
 elif dt_bias is not None or lower_bound is not None:raise ValueError('Raw gate parameters require A_log')
 b=beta.float().reshape(T,H);b=b.sigmoid() if beta_is_raw else b
 idx=indices.to(torch.int32).contiguous();boundaries=cu.to(torch.int32).contiguous()
 gate=gate[0].contiguous();b=b.contiguous()
 geometry=(T,idx.numel())
 if CAPTURE and geometry not in _captured_shapes and T>=128:
  p=Path(CAPTURE)
  if geometry!=(1024,1):p=p.with_name(p.stem+f'_t{T}_b{idx.numel()}'+p.suffix)
  if not p.exists():
   # Capture a single real text prefill at the first KDA layer; exclude startup.
   torch.save(dict(q=q[0].detach().clone(),k=k[0].detach().clone(),v=v[0].detach().clone(),
                   g=gate.clone(),beta=b.clone(),pool=states[idx.long()].clone(),
                   idx=torch.arange(idx.numel(),dtype=torch.int32),cu=boundaries.clone(),
                   model='moonshotai/Kimi-Linear-48B-A3B-Instruct',
                   revision='e1df551a447157d4658b573f9a695d57658590e9',
                   modality='text',scope='First KDA layer of a complete trained-model SGLang request'),p)
  _captured_shapes.add(geometry)
  start=time.perf_counter_ns() # Exclude one-time trace serialization.
 # Selection reads existing CPU metadata; both arms perform the same reads.
 lengths=[int(z) for z in (boundaries[1:]-boundaries[:-1]).tolist()]
 slots=idx.tolist()
 positive=[length for length,slot in zip(lengths,slots) if slot>=0 and length>0]
 active=len(positive)
 core_name='reference'
 if VARIANT=='flow' and positive:
  if torch.get_num_threads()==64 and all(length==1 for length in positive) and max(lengths)<=1 and active in (1,2,3):
   core_name='decode_pool8'
  elif max(positive)>16 and active*H>torch.get_num_threads() and max(positive)>=2*min(positive):
   core_name='balanced'
 prepared=time.perf_counter_ns()
 if core_name.startswith('decode_pool'):
  workers=8 if active<=3 else 16
  out,_=torch.ops.kda_flow.decode_pool(q[0],k[0],v[0],gate,b,states,idx,boundaries,128,workers,0)
 elif core_name=='balanced':
  out,_=torch.ops.kda_flow.balanced(q[0],k[0],v[0],gate,b,states,idx,boundaries,32,7,31)
 else:
  out,_=torch.ops.kda_flow.reference(q[0],k[0],v[0],gate,b,states,idx,boundaries,32,7,31)
 end=time.perf_counter_ns()
 if os.environ.get('AMX_DIAG_CONTROL'):
  import full_revalidation_runtime
  full_revalidation_runtime.record_core(dict(actual_variant=core_name,policy=VARIANT,tokens=T,heads=H,sequences=idx.numel(),active_sequences=active,lengths=lengths,indices=slots,preparation_ns=prepared-start,core_ns=end-prepared))
 elif PROFILE:
  line=dict(pid=os.getpid(),variant=VARIANT,tokens=T,heads=H,sequences=idx.numel(),preparation_ns=prepared-start,core_ns=end-prepared)
  with open(PROFILE,'a') as f:f.write(json.dumps(line)+'\n')
 return out.unsqueeze(0)


def install():
 # adapter.install uses its public adapter functions; its original loader is
 # replaced process-locally so no old measured KDA library is silently loaded.
 def load_flow():
  if not getattr(load_flow,'done',False):
   torch.ops.load_library('/workspace/.cache/torch_extensions/kda_flow/kda_flow.so')
   load_flow.done=True
 adapter.load=load_flow
 adapter.load()
 adapter.execute=execute
 adapter.install()
