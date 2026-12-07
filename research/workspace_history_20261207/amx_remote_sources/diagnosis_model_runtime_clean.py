from pathlib import Path
"""Same-loaded-model A/A and A/B timing with nested phase accounting."""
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
  t=time.perf_counter_ns()
  try:return original(*args,**kwargs)
  finally:context[name]=context.get(name,0)+time.perf_counter_ns()-t
 return wrapper

def install():
 import kda_runtime
 from sglang.srt.models import kimi_linear as m
 for cls,name in [(m.KimiMoE,'moe_ns'),(m.KimiDeltaAttention,'kda_attention_ns'),(m.KimiDecoderLayer,'decoder_layers_ns'),(m.KimiLinearModel,'model_body_ns')]:
  cls.forward=measured(name,cls.forward)
 original=m.KimiLinearForCausalLM.forward
 @functools.wraps(original)
 def outer(self,input_ids,positions,forward_batch,*args,**kwargs):
  global context
  config=json.loads(CONTROL.read_text())
  label=config['label'];assert label in ['baseline_A','baseline_B','optimized']
  kda_runtime.VARIANT='optimized' if label=='optimized' else 'baseline'
  enabled=config.get('profile',True)
  context=dict(label=label,measurement=config['measurement'],mode=str(forward_batch.forward_mode),tokens=int(input_ids.numel()),pid=os.getpid(),torch_threads=torch.get_num_threads(),kda_calls=0,kda_prepare_ns=0,kda_core_ns=0,kda_shapes=[]) if enabled else None
  before=resource.getrusage(resource.RUSAGE_SELF);sched0=[int(x) for x in Path('/proc/thread-self/schedstat').read_text().split()];cpu0=time.thread_time_ns();start=time.perf_counter_ns()
  try:return original(self,input_ids,positions,forward_batch,*args,**kwargs)
  finally:
   end=time.perf_counter_ns();cpu1=time.thread_time_ns();sched1=[int(x) for x in Path('/proc/thread-self/schedstat').read_text().split()];after=resource.getrusage(resource.RUSAGE_SELF)
   if context is not None:
    record=context;record['model_forward_ns']=end-start;record['caller_cpu_ns']=cpu1-cpu0;record['caller_schedstat_delta']=[b-a for a,b in zip(sched0,sched1)]
    record['cpu_user_s']=after.ru_utime-before.ru_utime;record['cpu_system_s']=after.ru_stime-before.ru_stime
    record['voluntary_switches']=after.ru_nvcsw-before.ru_nvcsw;record['involuntary_switches']=after.ru_nivcsw-before.ru_nivcsw
    # Disk serialization is outside model_forward_ns; HTTP timing includes it.
    context=None
    with PROFILE.open('a') as f:f.write(json.dumps(record,separators=(',',':'))+'\n')
   else:context=None
 m.KimiLinearForCausalLM.forward=outer
 print('AMX causal diagnosis: same-model A/A and A/B installed',flush=True)
