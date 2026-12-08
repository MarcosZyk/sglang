"""Shared full-team AMX gate projection for the supported decode shape."""
from pathlib import Path
import os
import torch
from .paths import BUILD
COUNTERS={"weight_packs":0,"output_buffers":0}
VALIDATION=[]
def install():
 from . import serving
 from sglang.srt.layers.linear import ColumnParallelBatchedLinear
 torch.ops.load_library(str(BUILD/"kda_gate_projection/kda_gate_projection.so"))
 op=torch.ops.kda_gate_projection;original=ColumnParallelBatchedLinear.forward
 def forward(self,x):
  model=serving._MODEL.get()
  if model is None or model["mode"]!="DECODE":return original(self,x)
  assert tuple(self.weight.shape)==(2,4096,128) and x.shape[0]==2 and x.shape[2]==128
  B=int(x.shape[1]);assert B in (1,2,4,8,16)
  key=(self.weight.data_ptr(),self.weight._version)
  if getattr(self,"_amx_gate_weight_key",None)!=key:
   self._amx_gate_packed=op.pack(self.weight);self._amx_gate_weight_key=key
   self._amx_gate_outputs={};self._amx_gate_checked=set();COUNTERS["weight_packs"]+=1
  if B not in self._amx_gate_outputs:
   self._amx_gate_outputs[B]=torch.empty((2,B,4096),dtype=x.dtype,device=x.device)
   COUNTERS["output_buffers"]+=1
  out=op.forward(x,self._amx_gate_packed,self._amx_gate_outputs[B])
  if B not in self._amx_gate_checked:
   assert serving.control()["phase"]!="main","Projection must be initialized and verified in warmup"
   ref=original(self,x);assert torch.equal(ref,out),"Gate projection differs from oneDNN"
   self._amx_gate_checked.add(B)
   VALIDATION.append({"batch":B,"weight_ptr":key[0],"bitwise_equal":True})
  return out
 ColumnParallelBatchedLinear.forward=forward
 print("FULL_TEAM_GATE_PROJECTION_READY",flush=True)
