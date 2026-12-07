"""Capture one real prefill conv and norm input; capture request is never timed."""
from pathlib import Path
import os,json,torch
import environment_model_runtime as parent
record_core=parent.record_core
O=Path(os.environ['AMX_BRIDGE_CAPTURE'])
def snapshot(t):return t.detach().clone()
def install():
 parent.install()
 from sglang.srt.layers.attention.linear import kda_backend
 original=kda_backend.causal_conv1d_fn
 def conv(x,weight,bias,activation,conv_states,has_initial_state,cache_indices,query_start_loc,seq_lens_cpu):
  if not (O/'conv.pt').exists() and x.shape[1]>=2048:
   ids=cache_indices.long();selected=conv_states[ids]
   torch.save(dict(x=snapshot(x),x_stride=list(x.stride()),weight=snapshot(weight),bias=None if bias is None else snapshot(bias),activation=activation,conv_states=snapshot(selected),state_stride=list(conv_states.stride()),has_initial_state=snapshot(has_initial_state),cache_indices=torch.arange(ids.numel(),dtype=cache_indices.dtype),query_start_loc=snapshot(query_start_loc),seq_lens_cpu=seq_lens_cpu),O/'conv.pt')
   print('ACTUAL BRIDGE CONV CAPTURE',list(x.shape),list(x.stride()),flush=True)
  return original(x,weight,bias,activation,conv_states,has_initial_state,cache_indices,query_start_loc,seq_lens_cpu)
 kda_backend.causal_conv1d_fn=conv
 from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
 old=FusedRMSNormGated.forward
 def norm(self,x,g,*args,**kwargs):
  if not (O/'norm.pt').exists() and x.numel()>=2048*32*128:
   torch.save(dict(x=snapshot(x),x_stride=list(x.stride()),g=snapshot(g),g_stride=list(g.stride()),weight=None if self.weight is None else snapshot(self.weight),bias=None if self.bias is None else snapshot(self.bias),eps=self.eps),O/'norm.pt')
   print('ACTUAL BRIDGE NORM CAPTURE',list(x.shape),list(x.stride()),list(g.stride()),flush=True)
  return old(self,x,g,*args,**kwargs)
 FusedRMSNormGated.forward=norm
