"""Four-arm materialization-control AMX KDA runtime with model-confirmed B1 caller participation.
Original and materialization preparation are explicit comparison arms.
Numerical diagnostics are separated from main timing; library math is unchanged.
Caller8 is restricted to64-thread H32 D128 one-token single-request decode.
Ragged prefill keeps the previously validated balanced guard; every other
geometry uses the fair reference implementation.
"""
from pathlib import Path
import json, os, time, torch
import sglang_adapter_optimality as adapter

VARIANT=os.environ.get('AMX_KIMI_KDA_VARIANT','baseline')
if VARIANT not in ('baseline','flow'):raise ValueError('Unknown KDA variant')
PROFILE=os.environ.get('AMX_KIMI_PROFILE_PATH')
PREPARATION='original'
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



def _select_core_name(*,variant,threads,heads,key_dim,lengths,slots):
 """Choose only model-confirmed decode geometry and checked ragged prefill."""
 if variant not in ('baseline','flow'):raise ValueError('Unknown KDA variant')
 if len(lengths)!=len(slots):raise ValueError('Sequence/slot metadata mismatch')
 if variant=='baseline':return 'reference'
 positive=[length for length,slot in zip(lengths,slots) if slot>=0 and length>0]
 if not positive:return 'reference'
 if (threads==64 and heads==32 and key_dim==128
     and len(lengths)==len(slots)==1 and lengths[0]==1 and slots[0]>=0):
  return 'decode_caller8'
 if max(positive)>16 and len(positive)*heads>threads and max(positive)>=2*min(positive):
  return 'balanced'
 return 'reference'



def _bitwise_equal(a,b):
 return a.dtype==b.dtype and a.shape==b.shape and torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))

def _prepare_gate(g,T,H,*,A_log=None,dt_bias=None,lower_bound=None,method='original'):
 """Owned-storage in-place gate evaluation, with the original fallback."""
 if method not in ('original','materialization'):raise ValueError('Unknown preparation method')
 materialized=method=='materialization' and A_log is not None
 gate=(g.clone() if g.dtype==torch.float32 else g.float()) if materialized else g.float()
 gate=gate.reshape(1,T,H,128)
 if A_log is not None:
  if A_log.numel()!=H:raise ValueError('A_log shape')
  if dt_bias is not None:
   if dt_bias.numel()!=H*128:raise ValueError('dt_bias shape')
   if materialized:gate.add_(dt_bias.float().reshape(1,1,H,128))
   else:gate=gate+dt_bias.float().reshape(1,1,H,128)
  factor=A_log.float().reshape(1,1,H,1).exp()
  if lower_bound is not None:
   if not -5<=lower_bound<0:raise ValueError('Invalid gate bound')
   if materialized:gate.mul_(factor).sigmoid_().mul_(lower_bound)
   else:gate=lower_bound*torch.sigmoid(factor*gate)
  else:
   if materialized:
    torch.ops.aten.softplus.out(gate,1,20,out=gate)
    torch.mul(-factor,gate,out=gate)
   else:gate=-factor*torch.nn.functional.softplus(gate)
 elif dt_bias is not None or lower_bound is not None:raise ValueError('Raw gate parameters require A_log')
 if materialized:assert gate.untyped_storage().data_ptr()!=g.untyped_storage().data_ptr(), 'In-place preparation aliases raw caller gate'
 return gate,materialized

def _execute_inner(q,k,v,g,beta,*,states,indices,cu,A_log=None,dt_bias=None,
            lower_bound=None,beta_is_raw=False,scale=None,chunk=32,mode=7,**kwargs):
 adapter._reject(kwargs)
 check_serving_affinity()
 start=time.perf_counter_ns()
 if q.device.type!='cpu' or q.ndim!=4 or q.shape[0]!=1 or q.shape[-1]!=128 or q.dtype!=torch.bfloat16:
  raise ValueError('CPU packed BF16 [1,T,H,128] required')
 if k.shape!=q.shape or v.shape!=q.shape or k.dtype!=q.dtype or v.dtype!=q.dtype:
  raise ValueError('QKV shapes/dtypes must match')
 if cu is None:raise ValueError('Explicit sequence boundaries required')
 if scale is not None and scale!=128**-.5:raise NotImplementedError('Native default query scale only')
 T,H=q.shape[1:3]
 import full_revalidation_runtime
 checking=full_revalidation_runtime.NUMERICAL_CHECK
 snapshots=None;reference_states=None
 if checking:
  inputs={'q':q,'k':k,'v':v,'g':g,'beta':beta,'indices':indices,'cu':cu}
  if A_log is not None:inputs['A_log']=A_log
  if dt_bias is not None:inputs['dt_bias']=dt_bias
  snapshots={name:value.detach().clone() for name,value in inputs.items()}
  reference_states=states.detach().clone()
 gate,materialized=_prepare_gate(g,T,H,A_log=A_log,dt_bias=dt_bias,lower_bound=lower_bound,method=PREPARATION)
 b=beta.float().reshape(T,H);b=b.sigmoid() if beta_is_raw else b
 idx=indices.to(torch.int32).contiguous();boundaries=cu.to(torch.int32).contiguous()
 gate=gate[0].contiguous();b=b.contiguous()
 # Selection reads existing CPU metadata; both arms perform the same reads.
 lengths=[int(z) for z in (boundaries[1:]-boundaries[:-1]).tolist()]
 slots=idx.tolist()
 positive=[length for length,slot in zip(lengths,slots) if slot>=0 and length>0]
 active=len(positive)
 core_name=_select_core_name(variant=VARIANT,threads=torch.get_num_threads(),
                             heads=H,key_dim=q.shape[-1],lengths=lengths,slots=slots)
 import full_revalidation_runtime
 if checking:
  original_gate,_=_prepare_gate(snapshots['g'],T,H,A_log=snapshots.get('A_log'),dt_bias=snapshots.get('dt_bias'),lower_bound=lower_bound,method='original')
  original_gate=original_gate[0].contiguous()
  original_beta=snapshots['beta'].float().reshape(T,H)
  if beta_is_raw:original_beta=original_beta.sigmoid()
  original_beta=original_beta.contiguous()
  assert _bitwise_equal(gate,original_gate), 'Materialization changed activated gate bits before state update'
  assert _bitwise_equal(b,original_beta), 'Beta bits differ before state update'
  reference_output,_=torch.ops.kda_flow.reference(snapshots['q'][0],snapshots['k'][0],snapshots['v'][0],original_gate,original_beta,reference_states,idx,boundaries,32,7,31)
 prepared=time.perf_counter_ns()
 if core_name=='decode_caller8':
  out,_=torch.ops.kda_caller_probe_20261110.decode(q[0],k[0],v[0],gate,b,states,idx,boundaries,8,2)
 elif core_name=='balanced':
  out,_=torch.ops.kda_flow.balanced(q[0],k[0],v[0],gate,b,states,idx,boundaries,32,7,31)
 else:
  out,_=torch.ops.kda_flow.reference(q[0],k[0],v[0],gate,b,states,idx,boundaries,32,7,31)
 end=time.perf_counter_ns()
 numerical=None
 if checking:
  assert _bitwise_equal(out,reference_output), 'Actual KDA output differs from isolated original-prep reference'
  assert _bitwise_equal(states,reference_states), 'Actual FP32 state differs from isolated reference'
  for name,value in inputs.items():assert _bitwise_equal(value,snapshots[name]), 'Caller input mutated: '+name
  numerical=dict(complete=True,gate_bitwise=True,beta_bitwise=True,output_bitwise=True,
                 full_state_pool_bitwise=True,caller_inputs_unchanged=True,reference_before_actual_state_write=True,
                 actual_variant=core_name,preparation=PREPARATION,materialized=materialized)
 branch=dict(gate_branch='activated' if A_log is None else ('bounded_sigmoid' if lower_bound is not None else 'softplus'),
             A_log_present=A_log is not None,dt_bias_present=dt_bias is not None,lower_bound=lower_bound,beta_is_raw=beta_is_raw,
             A_log_dtype=None if A_log is None else str(A_log.dtype),dt_bias_dtype=None if dt_bias is None else str(dt_bias.dtype))
 raw_gate=dict(dtype=str(g.dtype),shape=list(g.shape),strides=list(g.stride()),
               storage_offset=g.storage_offset(),requires_grad=g.requires_grad)
 gate_ownership=dict(materialized=materialized,activated_gate_storage_distinct=gate.untyped_storage().data_ptr()!=g.untyped_storage().data_ptr())
 line=dict(branch=branch,raw_gate=raw_gate,gate_ownership=gate_ownership,numerical_check=numerical,preparation_method=PREPARATION,actual_variant=core_name,policy=VARIANT,tokens=T,heads=H,sequences=idx.numel(),active_sequences=active,lengths=lengths,indices=slots,preparation_begin_ns=start,core_begin_ns=prepared,core_end_ns=end,preparation_ns=prepared-start,core_ns=end-prepared)
 return out.unsqueeze(0),line


def execute(*args,**kwargs):
 # Capture a real return boundary after the numerical/preparation implementation
 # has returned, then append shared metadata outside its complete core timer.
 out,line=_execute_inner(*args,**kwargs)
 line['wrapper_return_ns']=time.perf_counter_ns()
 import full_revalidation_runtime
 full_revalidation_runtime.record_core(line)
 return out


def install():
 # adapter.install uses its public adapter functions; its original loader is
 # replaced process-locally so no old measured KDA library is silently loaded.
 def load_flow():
  if not getattr(load_flow,'done',False):
   torch.ops.load_library('/workspace/.cache/torch_extensions/kda_flow/kda_flow.so')
   torch.ops.load_library('/workspace/.cache/torch_extensions/kda_caller_probe_20261110/kda_caller_probe_20261110.so')
   load_flow.done=True
 adapter.load=load_flow
 adapter.load()
 adapter.execute=execute
 adapter.install()
