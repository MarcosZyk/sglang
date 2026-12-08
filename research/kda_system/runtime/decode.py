"""Synchronous opt-in serving adapter. Cached constants and BF16 workspaces."""
from pathlib import Path
import torch
from .paths import BUILD
torch.ops.load_library(str(BUILD/"kda_decode_custom_20261202/kda_decode_custom_20261202.so"))
OP=torch.ops.kda_decode_custom
CONFIGS={"Base":(0,0,1),"FuseRow1":(2,0,1)}
CACHE={}
# Optional benchmark preparation; absent from normal serving and native C++.
BEFORE_KERNEL=None
COUNTERS={"packs":0,"workspace_allocations":0}
def identity(t):
 if t is None:return None
 return (id(t),t.data_ptr(),t._version,tuple(t.shape),tuple(t.stride()),t.dtype)
def forward(args,name,profile=False):
 x,g,b,ng,cw,cb,al,dt,nw,nb,cs,state,idx,cu,prefix,lower,eps,is_decode,_,_=args
 assert is_decode and name in CONFIGS
 key=tuple(identity(t) for t in (cw,cb,al,dt,nw,nb))
 item=CACHE.get(key)
 if item is None:
  item={"sources":(cw,cb,al,dt,nw,nb),"packed":OP.pack(cw,cb,al,dt,nw,nb),"buffers":{}}
  CACHE[key]=item;COUNTERS["packs"]+=1
 B,H=x.size(0),state.size(1);shape=(B,H)
 buffers=item["buffers"].get(shape)
 if buffers is None:
  buffers=(torch.empty(B,3*H*128,dtype=torch.bfloat16),torch.empty(B,H,128,dtype=torch.bfloat16),
   torch.empty(B,H*128,dtype=torch.bfloat16),torch.empty(B,dtype=torch.int64))
  item["buffers"][shape]=buffers;COUNTERS["workspace_allocations"]+=4
 qkv,core,out,indices=buffers
 indices.copy_(idx)
 mode,style,unroll=CONFIGS[name]
 if BEFORE_KERNEL is not None:
  BEFORE_KERNEL(x,g,b,ng,item["packed"],cs,state,indices,qkv,core,out)
 return OP.forward(x,g,b,ng,item["packed"],cs,state,indices,qkv,core,out,lower,eps,
  mode,style,unroll,True,profile)
