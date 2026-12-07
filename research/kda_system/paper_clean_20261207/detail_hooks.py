"""Fine layer/routing hooks enabled only in a separate diagnostic server."""
import functools,time
import runtime_clean as rt
def install():
 from sglang.srt.models import kimi_linear as model
 previous=model.KimiDecoderLayer.forward
 def record():
  r=rt._LAYER.get()
  return r if r and r["control"].get("detail") else None
 def register(module,name,routing=False):
  def pre(m,inputs):
   r=record()
   if r is not None:r.setdefault("_detail_starts",{})[name]=time.perf_counter_ns()
  def post(m,inputs,output):
   r=record()
   if r is None:return
   start=r["_detail_starts"].pop(name)
   r.setdefault("detail_ms",{})[name]=(time.perf_counter_ns()-start)/1e6
   if routing and r["mode"]=="DECODE":
    ids=getattr(output,"topk_ids",None)
    if ids is None and hasattr(output,"__getitem__"):
     try:ids=output[1]
     except Exception:pass
    if ids is None:raise RuntimeError("Cannot read actual routing IDs")
    r["routing"]={"shape":list(ids.shape),"expert_union":sorted(set(ids.reshape(-1).tolist())),
     "per_token_experts":ids.tolist()}
  module.register_forward_pre_hook(pre);module.register_forward_hook(post)
 @functools.wraps(previous)
 def layer(self,*args,**kwargs):
  if getattr(self.self_attn,"layer_idx",-1)==1 and rt.control().get("detail") and not getattr(self,"_clean_detail_hooks",False):
   register(self.self_attn.o_proj,"output_proj")
   for attr,name in (("shared_experts","moe_shared"),("gate","moe_router"),("topk","moe_topk"),("experts","moe_routed")):
    mod=getattr(self.mlp,attr,None)
    if mod is not None:register(mod,name,routing=attr=="topk")
   self._clean_detail_hooks=True
  return previous(self,*args,**kwargs)
 model.KimiDecoderLayer.forward=layer
 import torch
 previous_operator=torch.ops.kda_graph_ab_v2.forward
 names=("mixed_qkv","raw_gate","raw_beta","raw_norm_gate","conv_weight","conv_bias","A_log","dt_bias","norm_weight","norm_bias","conv_state","kda_state","cache_indices","cu","prefix_lengths")
 def operator(*args,**kwargs):
  r=record()
  if r is not None:
   tensors=[]
   for name,value in zip(names,args):
    if isinstance(value,torch.Tensor):
     tensors.append({"name":name,"shape":list(value.shape),"stride":list(value.stride()),"dtype":str(value.dtype),
      "logical_bytes":value.numel()*value.element_size(),"storage_bytes":value.untyped_storage().nbytes(),
      "storage_ptr":value.untyped_storage().data_ptr(),"storage_offset":value.storage_offset()})
   r["input_tensors"]=tensors
  return previous_operator(*args,**kwargs)
 torch.ops.kda_graph_ab_v2.forward=operator
