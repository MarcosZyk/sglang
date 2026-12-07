"""Isolated profiling for reproduction of the original negative A3B workloads.
Coarse partitions are exclusive after subtraction; nested MoE details are not
summed twice. Observer clocks and serialization have explicit controls.
"""
from pathlib import Path
import functools,json,os,resource,time
import torch
CONTROL=Path(os.environ['AMX_DIAG_CONTROL'])
PROFILE=Path(os.environ['AMX_DIAG_PROFILE'])
context=None

def record_core(line):
 if context is None:return
 context['kda_calls']+=1
 context['kda_prepare_ns']+=line['preparation_ns']
 context['kda_core_ns']+=line['core_ns']
 context['kda_shapes'].append([line['tokens'],line['heads'],line['sequences']])

def measured(name,original):
 @functools.wraps(original)
 def wrapper(*args,**kwargs):
  if context is None:return original(*args,**kwargs)
  usage=resource.getrusage(resource.RUSAGE_SELF);start=time.perf_counter_ns();cpu=time.thread_time_ns()
  try:return original(*args,**kwargs)
  finally:
   context[name+'_ns']=context.get(name+'_ns',0)+time.perf_counter_ns()-start
   context[name+'_caller_cpu_ns']=context.get(name+'_caller_cpu_ns',0)+time.thread_time_ns()-cpu
   after=resource.getrusage(resource.RUSAGE_SELF)
   for attr in ['ru_minflt','ru_majflt','ru_utime','ru_stime']:
    key=name+'_'+attr;context[key]=context.get(key,0)+getattr(after,attr)-getattr(usage,attr)
 return wrapper

def install():
 import resident_bridge_v3 as resident_bridge
 resident_bridge.install()
 import kda_runtime
 from sglang.srt.models import kimi_linear as m
 from sglang.srt.layers.attention.linear import kda_backend
 kda_backend.causal_conv1d_fn=measured('conv_prefill',kda_backend.causal_conv1d_fn)
 kda_backend.causal_conv1d_update=measured('conv_decode',kda_backend.causal_conv1d_update)
 from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
 FusedRMSNormGated.forward=measured('kda_output_norm',FusedRMSNormGated.forward)
 original_delta_init=m.KimiDeltaAttention.__init__
 @functools.wraps(original_delta_init)
 def delta_init(self,*args,**kwargs):
  original_delta_init(self,*args,**kwargs)
  for attr in ['q_proj','k_proj','v_proj','o_proj','f_proj','g_proj','b_proj','beta_proj','f_a_proj','f_b_proj','g_a_proj','g_b_proj']:
   if hasattr(self,attr):
    module=getattr(self,attr)
    if hasattr(module,'forward'):module.forward=measured('kda_'+attr,module.forward)
 m.KimiDeltaAttention.__init__=delta_init
 original_init=m.KimiMoE.__init__
 @functools.wraps(original_init)
 def init(self,*args,**kwargs):
  original_init(self,*args,**kwargs)
  for attr,name in [('gate','moe_router'),('topk','moe_topk'),('experts','moe_routed'),('shared_experts','moe_shared')]:
   if hasattr(self,attr):
    module=getattr(self,attr);module.forward=measured(name,module.forward)
 m.KimiMoE.__init__=init
 for cls,name in [(m.KimiMoE,'moe'),(m.KimiDeltaAttention,'kda_attention'),(m.KimiDecoderLayer,'decoder_layers'),(m.KimiLinearModel,'model_body')]:
  cls.forward=measured(name,cls.forward)
 original=m.KimiLinearForCausalLM.forward
 @functools.wraps(original)
 def outer(self,input_ids,positions,forward_batch,*args,**kwargs):
  global context
  config=json.loads(CONTROL.read_text());label=config['label']
  assert label in ['baseline_A','fixed_CM_A','fixed_CM_B','adaptive_CM'];resident_bridge.MODE='both_cm' if label in ['fixed_CM_A','fixed_CM_B'] else ('both_cm_adaptive' if label=='adaptive_CM' else 'off')
  kda_runtime.VARIANT='baseline'
  context=dict(label=label,measurement=config['measurement'],mode=str(forward_batch.forward_mode),tokens=int(input_ids.numel()),batch_size=int(forward_batch.batch_size),pid=os.getpid(),torch_threads=torch.get_num_threads(),kda_calls=0,kda_prepare_ns=0,kda_core_ns=0,kda_shapes=[]) if config.get('profile',True) else None
  if context is not None:
   for key in ['seq_lens_cpu','extend_seq_lens_cpu','extend_prefix_lens_cpu']:
    value=getattr(forward_batch,key,None)
    if value is not None:context[key]=value.tolist() if hasattr(value,'tolist') else list(value)
  before=resource.getrusage(resource.RUSAGE_SELF)
  sched0=[int(x) for x in Path('/proc/thread-self/schedstat').read_text().split()]
  cpu0=time.thread_time_ns();start=time.perf_counter_ns()
  try:return original(self,input_ids,positions,forward_batch,*args,**kwargs)
  finally:
   end=time.perf_counter_ns();cpu1=time.thread_time_ns()
   sched1=[int(x) for x in Path('/proc/thread-self/schedstat').read_text().split()]
   after=resource.getrusage(resource.RUSAGE_SELF)
   if context is not None:
    record=context;context=None
    record.update(model_forward_ns=end-start,caller_cpu_ns=cpu1-cpu0,caller_schedstat_delta=[b-a for a,b in zip(sched0,sched1)],cpu_user_s=after.ru_utime-before.ru_utime,cpu_system_s=after.ru_stime-before.ru_stime,minor_faults=after.ru_minflt-before.ru_minflt,major_faults=after.ru_majflt-before.ru_majflt,voluntary_switches=after.ru_nvcsw-before.ru_nvcsw,involuntary_switches=after.ru_nivcsw-before.ru_nivcsw)
    with PROFILE.open('a') as f:f.write(json.dumps(record,separators=(',',':'))+'\n')
   else:context=None
 m.KimiLinearForCausalLM.forward=outer
 print('AMX matched-negative diagnosis installed: A/A, KDA/MoE partitions, actual batch geometry',flush=True)
