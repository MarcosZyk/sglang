"""Four-way KDA-core x short-convolution replay hooks for A3B serving."""
from pathlib import Path
import functools, json, os, time
CONTROL=Path(os.environ["AMX_DIAG_CONTROL"])
GEOMETRY=Path(os.environ["AMX_REVALIDATION_GEOMETRY"])
PROFILE=Path(os.environ["AMX_DIAG_PROFILE"])
geometry=None
context=None
active_layer=None
LABELS={
 "reference_A":("baseline","reference"),
 "reference_B":("baseline","reference"),
 "core_only":("optimized","reference"),
 "conv_only":("baseline","direct"),
 "both":("optimized","direct"),
}
def metadata(config,input_ids,forward_batch):
 item=dict(label=config["label"],measurement=config["measurement"],
           mode=int(forward_batch.forward_mode),tokens=int(input_ids.numel()),
           batch_size=int(forward_batch.batch_size),pid=os.getpid(),
           kda_calls=0,kda_core_ns=0,kda_prepare_ns=0,
           layer1_calls=0,layer1_ns=0,layer1_core_ns=0,layer1_prepare_ns=0,
           conv_dispatch={},conv_input_layouts={},executed_cores={})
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
  global geometry,context
  config=json.loads(CONTROL.read_text())
  core_variant,conv_variant=LABELS[config["label"]]
  kda_runtime.VARIANT=core_variant
  bridge.MODE="both_cm_adaptive"
  direct.VARIANT=conv_variant
  geometry=metadata(config,input_ids,forward_batch) if config.get("geometry",True) else None
  context=metadata(config,input_ids,forward_batch) if config.get("profile",False) else None
  direct.ACTIVE_COUNTERS=geometry
  try:return original(self,input_ids,positions,forward_batch,*args,**kwargs)
  finally:
   direct.ACTIVE_COUNTERS=None
   record=context;context=None
   if record is not None:
    with PROFILE.open("a") as file:file.write(json.dumps(record,separators=(",",":"))+"\n")
   emit_geometry()
 model.KimiLinearForCausalLM.forward=outer
 print("A3B short-convolution factorial hooks installed",flush=True)
