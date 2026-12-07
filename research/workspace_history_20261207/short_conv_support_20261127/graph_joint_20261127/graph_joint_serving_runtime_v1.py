"""A3B KDA comparison with diagnostic-selected, shape-aware common gate policy."""
from pathlib import Path
import functools, json, os, time
import torch
CONTROL=Path(os.environ["AMX_DIAG_CONTROL"])
GEOMETRY=Path(os.environ["AMX_REVALIDATION_GEOMETRY"])
PROFILE=Path(os.environ["AMX_DIAG_PROFILE"])
geometry=None
context=None
active_layer=None
GATE_POLICY="adaptive"
CASE_ID="warmup1024"
PHASE_PREFILL=True
VERIFY_GATE=False
ORIGINAL_PREPARE=None
LABELS={
 "reference_A":("baseline","direct","adaptive"),
 "reference_B":("baseline","direct","adaptive"),
 "amx_core":("optimized","direct","adaptive"),
 "alternate_gate":("baseline","direct","alternate"),
 "amx_alternate_gate":("optimized","direct","alternate"),
}

def owned_prepare(g,beta,T,H,*,A_log=None,dt_bias=None,lower_bound=None,beta_is_raw=False):
 if A_log is None:
  return ORIGINAL_PREPARE(g,beta,T,H,A_log=A_log,dt_bias=dt_bias,
                          lower_bound=lower_bound,beta_is_raw=beta_is_raw)
 gate=g.clone() if g.dtype==torch.float32 else g.float()
 gate=gate.reshape(T,H,128)
 if A_log.numel()!=H:raise ValueError("A_log shape")
 if dt_bias is not None:
  if dt_bias.numel()!=H*128:raise ValueError("dt_bias shape")
  gate.add_(dt_bias.float().reshape(1,H,128))
 factor=A_log.float().reshape(1,H,1).exp()
 if lower_bound is None:
  torch.ops.aten.softplus.out(gate,1,20,out=gate)
  torch.mul(-factor,gate,out=gate)
 else:
  if not -5<=lower_bound<0:raise ValueError("gate bound")
  gate.mul_(factor).sigmoid_().mul_(lower_bound)
 b=beta.float().reshape(T,H)
 b=b.sigmoid() if beta_is_raw else b
 return gate.contiguous(),b.contiguous()

def prepare_dispatch(g,beta,T,H,**kwargs):
 preferred_owned=CASE_ID=="M_B4_equal"
 owned=PHASE_PREFILL and ((GATE_POLICY=="adaptive" and preferred_owned) or
                          (GATE_POLICY=="alternate" and not preferred_owned))
 if owned:
  gate,b=owned_prepare(g,beta,T,H,**kwargs)
  if VERIFY_GATE:
   ref_gate,ref_b=ORIGINAL_PREPARE(g,beta,T,H,**kwargs)
   assert torch.equal(gate.view(torch.uint8),ref_gate.view(torch.uint8))
   assert torch.equal(b.view(torch.uint8),ref_b.view(torch.uint8))
   assert gate.untyped_storage().data_ptr()!=g.untyped_storage().data_ptr()
   if geometry is not None:geometry["gate_bitwise_checks"]+=1
 else:
  gate,b=ORIGINAL_PREPARE(g,beta,T,H,**kwargs)
 if geometry is not None:
  geometry["gate_prepare_calls"]+=1
  branch="raw" if kwargs.get("A_log") is None else ("bounded" if kwargs.get("lower_bound") is not None else "softplus")
  key=f"{branch}:{T}:{H}:{g.dtype}:{tuple(g.stride())}:{'owned' if owned else 'original'}"
  geometry["gate_shapes"][key]=geometry["gate_shapes"].get(key,0)+1
 return gate,b

def metadata(config,input_ids,forward_batch):
 item=dict(label=config["label"],measurement=config["measurement"],
           mode=int(forward_batch.forward_mode),tokens=int(input_ids.numel()),
           batch_size=int(forward_batch.batch_size),pid=os.getpid(),
           kda_calls=0,kda_core_ns=0,kda_prepare_ns=0,
           layer1_calls=0,layer1_ns=0,layer1_core_ns=0,layer1_prepare_ns=0,
           conv_dispatch={},conv_input_layouts={},executed_cores={},
           gate_policy=GATE_POLICY,case_id=CASE_ID,
           gate_prepare_calls=0,gate_bitwise_checks=0,gate_shapes={})
 for key in ("seq_lens_cpu","extend_seq_lens_cpu","extend_prefix_lens_cpu"):
  value=getattr(forward_batch,key,None)
  if value is not None:item[key]=value.tolist() if hasattr(value,"tolist") else list(value)
 return item
def record_core(line):
 if geometry is not None:
  geometry["kda_calls"]+=1
  geometry["kda_core_ns"]+=line["core_ns"]
  geometry["kda_prepare_ns"]+=line["preparation_ns"]
  if active_layer==1:
   geometry["layer1_core_ns"]+=line["core_ns"]
   geometry["layer1_prepare_ns"]+=line["preparation_ns"]
  key=f'{line["actual_variant"]}:{line["tokens"]}:{line["heads"]}:{line["sequences"]}'
  geometry["executed_cores"][key]=geometry["executed_cores"].get(key,0)+1
 if context is not None:
  context["kda_core_ns"]+=line["core_ns"]
  context["kda_prepare_ns"]+=line["preparation_ns"]
def measured_conv(name,original):
 @functools.wraps(original)
 def wrapper(*args,**kwargs):
  if context is None:return original(*args,**kwargs)
  start=time.perf_counter_ns()
  try:return original(*args,**kwargs)
  finally:
   elapsed=time.perf_counter_ns()-start
   context[name+"_ns"]=context.get(name+"_ns",0)+elapsed
   if active_layer==1:
    key="layer1_"+name+"_ns"
    context[key]=context.get(key,0)+elapsed
 return wrapper
def emit_geometry():
 global geometry
 if geometry is not None:
  with GEOMETRY.open("a") as file:file.write(json.dumps(geometry,separators=(",",":"))+"\n")
 geometry=None
def install():
 global geometry,context,active_layer
 import resident_bridge_v3 as bridge
 bridge.install()
 import direct_short_conv_runtime as direct
 direct.install()
 import kda_runtime
 import sglang_runtime_v2 as shared
 global ORIGINAL_PREPARE
 ORIGINAL_PREPARE=shared.prepare
 shared.prepare=prepare_dispatch
 from sglang.srt.models import kimi_linear as model
 from sglang.srt.layers.attention.linear import kda_backend
 kda_backend.causal_conv1d_fn=measured_conv("conv_prefill",kda_backend.causal_conv1d_fn)
 kda_backend.causal_conv1d_update=measured_conv("conv_decode",kda_backend.causal_conv1d_update)
 original_layer=model.KimiDecoderLayer.forward
 @functools.wraps(original_layer)
 def selected_layer(self,*args,**kwargs):
  global active_layer
  layer_id=getattr(getattr(self,"self_attn",None),"layer_idx",None)
  if geometry is None or layer_id!=1:return original_layer(self,*args,**kwargs)
  previous=active_layer;active_layer=1;start=time.perf_counter_ns()
  try:return original_layer(self,*args,**kwargs)
  finally:
   geometry["layer1_ns"]+=time.perf_counter_ns()-start
   geometry["layer1_calls"]+=1
   if context is not None:
    context["layer1_ns"]+=time.perf_counter_ns()-start
    context["layer1_calls"]+=1
   active_layer=previous
 model.KimiDecoderLayer.forward=selected_layer
 original=model.KimiLinearForCausalLM.forward
 @functools.wraps(original)
 def outer(self,input_ids,positions,forward_batch,*args,**kwargs):
  global geometry,context,GATE_POLICY,CASE_ID,PHASE_PREFILL,VERIFY_GATE
  config=json.loads(CONTROL.read_text())
  core_variant,conv_variant,gate_policy=LABELS[config["label"]]
  GATE_POLICY=gate_policy
  CASE_ID=config["case_id"]
  PHASE_PREFILL=not forward_batch.forward_mode.is_decode()
  VERIFY_GATE=bool(config.get("verify_gate",False))
  kda_runtime.VARIANT=core_variant
  bridge.MODE="both_cm_adaptive"
  direct.VARIANT=conv_variant
  geometry=metadata(config,input_ids,forward_batch) if config.get("geometry",True) else None
  context=metadata(config,input_ids,forward_batch) if config.get("profile",False) else None
  direct.ACTIVE_COUNTERS=geometry
  model_start=time.perf_counter_ns()
  try:return original(self,input_ids,positions,forward_batch,*args,**kwargs)
  finally:
   if geometry is not None:geometry["model_ns"]=time.perf_counter_ns()-model_start
   direct.ACTIVE_COUNTERS=None
   record=context;context=None
   if record is not None:
    with PROFILE.open("a") as file:file.write(json.dumps(record,separators=(",",":"))+"\n")
   emit_geometry()
 model.KimiLinearForCausalLM.forward=outer
 print("A3B joint KDA common-engineering hooks installed",flush=True)
