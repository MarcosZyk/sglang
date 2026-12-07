"""Isolated CPU bridge prototype. Fresh output ownership, bounded per-thread scratch.
This is not the KDA core, and it is opt-in only in the bridge-model campaign.
"""
import threading,time,json
from collections import OrderedDict
import torch
import torch.nn.functional as F
MODE='off'
LOCAL=threading.local()
def pool(kind,key,build):
 if not hasattr(LOCAL,'pools'):LOCAL.pools={}
 cache=LOCAL.pools.setdefault(kind,OrderedDict())
 if key not in cache:
  started=time.perf_counter_ns();cache[key]=build()
  for x in cache[key].values():x.zero_()
  setup_ms=(time.perf_counter_ns()-started)/1e6
  print('BRIDGE_WORKSPACE_SETUP '+json.dumps(dict(kind=kind,key=key,setup_ms=setup_ms,bytes=sum(x.numel()*x.element_size() for x in cache[key].values()))),flush=True)
  while len(cache)>3:cache.popitem(last=False)
 cache.move_to_end(key);return cache[key]
def install():
 from sglang.srt.layers.attention.linear import kda_backend
 old=kda_backend.causal_conv1d_fn
 def conv(x,weight,bias,activation,conv_states,has_initial_state,cache_indices,query_start_loc,seq_lens_cpu):
  if MODE not in ['conv','both','conv_cm','both_cm','both_cm_adaptive'] or weight.dtype!=torch.float32 or len(cache_indices)!=1 or activation not in ['silu',None]:
   return old(x,weight,bias,activation,conv_states,has_initial_state,cache_indices,query_start_loc,seq_lens_cpu)
  C,W=weight.shape;T=x.shape[1];starts=query_start_loc.tolist();ids=cache_indices.tolist();assert starts==[0,T] and ids[0]>=0 and T>0
  b=pool('conv_CM' if MODE in ['conv_cm','both_cm','both_cm_adaptive'] else 'conv_TM',(C,T,W),lambda:dict(xf=torch.empty_like(x,dtype=torch.float32),ext=(torch.empty(C,T+W-1,dtype=torch.float32) if MODE in ['conv_cm','both_cm','both_cm_adaptive'] else torch.empty_strided((C,T+W-1),(1,C),dtype=torch.float32))))
  result=torch.empty_like(x);history=conv_states[ids[0]].float() if bool(has_initial_state[0]) else torch.zeros(C,W-1)
  b['xf'].copy_(x);torch.cat((history,b['xf']),dim=1,out=b['ext']);output=F.conv1d(b['ext'].unsqueeze(0),weight.unsqueeze(1),bias=bias,groups=C).squeeze(0)
  if activation=='silu':output=F.silu(output,inplace=True)
  result.copy_(output);conv_states[ids[0]].copy_(b['ext'][:,-(W-1):]);return result
 kda_backend.causal_conv1d_fn=conv
 from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
 oldnorm=FusedRMSNormGated.forward
 def norm(self,x,g,residual=None,prenorm=False,residual_in_fp32=False):
  if MODE not in ['norm','both','both_cm','both_cm_adaptive'] or (MODE=='both_cm_adaptive' and x.numel()<=4096) or x.device.type!='cpu' or x.dtype!=torch.bfloat16 or self.activation!='sigmoid' or residual is not None or prenorm or residual_in_fp32:
   return oldnorm(self,x,g,residual,prenorm,residual_in_fp32)
  def build():
   b={n:torch.empty_like(x,dtype=torch.float32) for n in ['xf','xf2','sq','scaled','weighted','biased','product']};b.update({n:torch.empty_like(g,dtype=torch.float32) for n in ['gf','sig']});small=list(x.shape);small[-1]=1;b.update({n:torch.empty(small,dtype=torch.float32) for n in ['mean','eps','inv']});return b
  b=pool('norm',(tuple(x.shape),tuple(g.shape)),build);b['xf'].copy_(x);b['xf2'].copy_(x);torch.mul(b['xf2'],b['xf2'],out=b['sq']);torch.mean(b['sq'],dim=-1,keepdim=True,out=b['mean']);torch.add(b['mean'],self.eps,out=b['eps']);torch.rsqrt(b['eps'],out=b['inv']);torch.mul(b['xf'],b['inv'],out=b['scaled']);value=b['scaled']
  if self.weight is not None:torch.mul(value,self.weight.float(),out=b['weighted']);value=b['weighted']
  if self.bias is not None:torch.add(value,self.bias.float(),out=b['biased']);value=b['biased']
  b['gf'].copy_(g);torch.sigmoid(b['gf'],out=b['sig']);torch.mul(value,b['sig'],out=b['product']);return b['product'].to(x.dtype)
 FusedRMSNormGated.forward=norm
