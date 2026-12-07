"""Frozen-variant replay hooks. Main latency has no stage/resource profiling.
Optional forward geometry verifies actual batches and the core really executed.
Stage profiling is enabled only in the subsequent diagnostic phase.
"""
from pathlib import Path
import functools,json,os,resource,time
import torch
CONTROL=Path(os.environ['AMX_DIAG_CONTROL'])
PROFILE=Path(os.environ['AMX_DIAG_PROFILE'])
GEOMETRY=Path(os.environ['AMX_REVALIDATION_GEOMETRY'])
context=None
geometry=None
_flow_setup_done=False
LABELS={
 'fixed_A':('baseline','both_cm_adaptive'),
 'fixed_B':('baseline','both_cm_adaptive'),
 'flow':('flow','both_cm_adaptive'),
}

def record_core(line):
 if geometry is not None:
  geometry['kda_calls']+=1
  geometry['kda_core_ns']+=line['core_ns']
  geometry['kda_prepare_ns']+=line['preparation_ns']
  geometry['kda_geometries'].append([line[k] for k in ['tokens','heads','sequences','active_sequences','lengths','indices']])
  key=f"{line['actual_variant']}:{line['tokens']}:{line['heads']}:{line['sequences']}"
  geometry['executed_cores'][key]=geometry['executed_cores'].get(key,0)+1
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

def emit_geometry():
 global geometry
 if geometry is not None:
  with GEOMETRY.open('a') as f:f.write(json.dumps(geometry,separators=(',',':'))+'\n')
 geometry=None

def metadata(config,input_ids,forward_batch):
 data=dict(label=config['label'],measurement=config['measurement'],mode=int(forward_batch.forward_mode),tokens=int(input_ids.numel()),batch_size=int(forward_batch.batch_size),pid=os.getpid(),torch_threads=torch.get_num_threads(),kda_calls=0,kda_core_ns=0,kda_prepare_ns=0,kda_geometries=[],executed_cores={})
 for key in ['seq_lens_cpu','extend_seq_lens_cpu','extend_prefix_lens_cpu']:
  value=getattr(forward_batch,key,None)
  if value is not None:data[key]=value.tolist() if hasattr(value,'tolist') else list(value)
 return data

def install():
 import resident_bridge_v3 as bridge
 bridge.install()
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
  global context,geometry,_flow_setup_done
  config=json.loads(CONTROL.read_text());variant,bridge.MODE=LABELS[config['label']]
  if config.get('setup_pools',False) and not _flow_setup_done:
   # The scheduler's actual model caller initializes workers before timed arms.
   import ctypes,threading
   kda_runtime.check_serving_affinity()
   libc=ctypes.CDLL(None);libc.sched_getcpu.restype=ctypes.c_int
   before=sorted(int(p.name) for p in Path('/proc/self/task').iterdir())
   setup=dict(pid=os.getpid(),caller_tid=threading.get_native_id(),caller_cpu=libc.sched_getcpu(),caller_affinity=sorted(os.sched_getaffinity(0)),omp_places=os.environ.get('OMP_PLACES'),pools={})
   # Cold diagnostics only: capture the already bound scheduler OpenMP team.
   # No private probe pool is constructed and timed model forwards are untouched.
   torch.ops.load_library('/workspace/.cache/torch_extensions/kda_executor_probe/kda_executor_probe.so')
   start=time.perf_counter_ns();team=torch.ops.kda_executor_probe.omp_mapping(64).tolist()
   setup['cold_omp_mapping_wall_ns']=time.perf_counter_ns()-start
   expected=[int(c) for c in os.environ['SGLANG_CPU_OMP_THREADS_BIND'].split(',')]
   assert len(team)==64 and len({row[1] for row in team})==64
   assert sorted(row[2] for row in team)==sorted(expected)
   assert all(row[3]==1 and row[4]==64 for row in team)
   assert team[0][1]==setup['caller_tid']
   setup['omp_team_mapping']=team
   for workers in [8,16]:
    start=time.perf_counter_ns();mapping=torch.ops.kda_flow.mapping_pool(workers).tolist()
    elapsed=time.perf_counter_ns()-start
    assert all(row[1]==row[2] and row[3]==1 for row in mapping)
    setup['pools'][str(workers)]=dict(mapping=mapping,cold_probe_wall_ns=elapsed,worker_constructor_ns=torch.ops.kda_flow.pool_setup_ns(workers))
   setup['task_ids_before']=before
   setup['task_ids_after']=sorted(int(p.name) for p in Path('/proc/self/task').iterdir())
   target=Path(os.environ['AMX_FLOW_POOL_SETUP']);target.write_text(json.dumps(setup,indent=2)+'\n')
   _flow_setup_done=True
  kda_runtime.VARIANT=variant
  geometry=metadata(config,input_ids,forward_batch) if config.get('geometry',True) else None
  context=dict(metadata(config,input_ids,forward_batch),kda_prepare_ns=0,kda_core_ns=0,kda_shapes=[]) if config.get('profile',False) else None
  # No schedstat/rusage/stage clocks in the primary validation matrix.
  if context is None:
   begin=time.perf_counter_ns()
   try:return original(self,input_ids,positions,forward_batch,*args,**kwargs)
   finally:
    if geometry is not None:geometry['model_forward_ns']=time.perf_counter_ns()-begin
    emit_geometry()
  before=resource.getrusage(resource.RUSAGE_SELF)
  sched0=[int(x) for x in Path('/proc/thread-self/schedstat').read_text().split()]
  cpu0=time.thread_time_ns();start=time.perf_counter_ns()
  try:return original(self,input_ids,positions,forward_batch,*args,**kwargs)
  finally:
   end=time.perf_counter_ns();cpu1=time.thread_time_ns()
   sched1=[int(x) for x in Path('/proc/thread-self/schedstat').read_text().split()]
   after=resource.getrusage(resource.RUSAGE_SELF)
   record=context;context=None
   record.update(model_forward_ns=end-start,caller_cpu_ns=cpu1-cpu0,caller_schedstat_delta=[b-a for a,b in zip(sched0,sched1)],cpu_user_s=after.ru_utime-before.ru_utime,cpu_system_s=after.ru_stime-before.ru_stime,minor_faults=after.ru_minflt-before.ru_minflt,major_faults=after.ru_majflt-before.ru_majflt,voluntary_switches=after.ru_nvcsw-before.ru_nvcsw,involuntary_switches=after.ru_nivcsw-before.ru_nivcsw)
   with PROFILE.open('a') as f:f.write(json.dumps(record,separators=(',',':'))+'\n')
   emit_geometry()
 m.KimiLinearForCausalLM.forward=outer
 print('AMX full revalidation installed: reference A/A and flow arms; main stage profiling OFF',flush=True)
