"""Experimental process-local SGLang CPU KDA extend/decode implementation.
Persistent FP32 [slot,H,V,K]. No full-model serving or speculative support claim.
"""
from pathlib import Path
import torch
_loaded=False

def load():
 global _loaded
 if not Path('/.dockerenv').exists():raise RuntimeError('Docker required')
 if not _loaded:
  torch.ops.load_library('/workspace/.cache/torch_extensions/kda_optimality/kda_optimality.so');_loaded=True

def _reject(kwargs):
 for key,value in kwargs.items():
  if value is not None and value is not False:
   raise NotImplementedError(f'CPU KDA does not implement {key}; state was not modified')

def execute(q,k,v,g,beta,*,states,indices,cu,A_log=None,dt_bias=None,lower_bound=None,beta_is_raw=False,scale=None,chunk=32,mode=7,**kwargs):
 _reject(kwargs);load()
 if q.device.type!='cpu' or q.ndim!=4 or q.shape[0]!=1 or q.shape[-1]!=128 or q.dtype!=torch.bfloat16:raise ValueError('CPU BF16 packed [1,T,H,128] required')
 if k.shape!=q.shape or v.shape!=q.shape or k.dtype!=q.dtype or v.dtype!=q.dtype:raise ValueError('QKV shapes/dtypes must match')
 if cu is None:raise ValueError('explicit sequence boundaries required')
 if scale is not None and scale!=128**-.5:raise NotImplementedError('Only native default query scale is supported')
 T,H=q.shape[1:3]
 gate=g.float().reshape(1,T,H,128)
 if A_log is not None:
  if A_log.numel()!=H:raise ValueError('A_log must contain one value per active head')
  if dt_bias is not None:
   if dt_bias.numel()!=H*128:raise ValueError('dt_bias shape')
   gate=gate+dt_bias.float().reshape(1,1,H,128)
  factor=A_log.float().reshape(1,1,H,1).exp()
  if lower_bound is not None:
   if not -5<=lower_bound<0:raise ValueError('safe gate bound must be in [-5,0)')
   gate=lower_bound*torch.sigmoid(factor*gate)
  else:gate=-factor*torch.nn.functional.softplus(gate)
 elif dt_bias is not None or lower_bound is not None:raise ValueError('raw gate parameters require A_log')
 b=beta.float().reshape(T,H);b=b.sigmoid() if beta_is_raw else b
 out,_=torch.ops.kda_optimality.forward(q[0],k[0],v[0],gate[0].contiguous(),b.contiguous(),states,indices.to(torch.int32).contiguous(),cu.to(torch.int32).contiguous(),chunk,mode,7)
 return out.unsqueeze(0)

def cpu_chunk_kda(q,k,v,g,beta,*,initial_state,initial_state_indices,use_qk_l2norm_in_kernel=True,cu_seqlens=None,A_log=None,dt_bias=None,lower_bound=None,beta_is_raw=False,output_intermediate_states=False,track_state=None,track_chunk_idx=None,scale=None,chunk_indices=None,chunk_offsets=None,**kwargs):
 if not use_qk_l2norm_in_kernel:raise NotImplementedError('Native QK normalization required')
 _reject(dict(output_intermediate_states=output_intermediate_states,track_state=track_state,track_chunk_idx=track_chunk_idx,**kwargs))
 # chunk_indices/offsets are scheduling metadata. CPU derives chunks from cu.
 return execute(q,k,v,g,beta,states=initial_state,indices=initial_state_indices,cu=cu_seqlens,A_log=A_log,dt_bias=dt_bias,lower_bound=lower_bound,beta_is_raw=beta_is_raw,scale=scale)

def cpu_decode(self,q,k,v,a,b,*,A_log,dt_bias,ssm_states,cache_indices,query_start_loc,lower_bound=None,**kwargs):
 return execute(q,k,v,a,b,states=ssm_states,indices=cache_indices,cu=query_start_loc,A_log=A_log,dt_bias=dt_bias,lower_bound=lower_bound,beta_is_raw=True,**kwargs)

def unsupported_verify(self,*args,**kwargs):raise NotImplementedError('CPU speculative verification and snapshots are not implemented; committed state was not modified')

def install():
 from sglang.srt.layers.attention.linear.kernels import kda_triton
 load();kda_triton.chunk_kda=cpu_chunk_kda
 kda_triton.TritonKDAKernel.decode=cpu_decode
 kda_triton.TritonKDAKernel.target_verify=unsupported_verify
 kda_triton.TritonKDAKernel.supports_track_state_snapshot=False
 return kda_triton.TritonKDAKernel()
