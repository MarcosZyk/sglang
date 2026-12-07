"""Opt-in, new-process SGLang binding for selected AMX KDA cache tuning.
Raw-gate activation and unsupported-option guards reuse the frozen common
adapter. Importing this file never changes a running server.
"""
from pathlib import Path
import sys,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gpu_naive_port_v5_20261111 import sglang_runtime_v2 as shared
from . import selected_runtime
def execute(q,k,v,g,beta,*,states,indices,cu,A_log=None,dt_bias=None,lower_bound=None,beta_is_raw=False,scale=None,phase="prefill",**kwargs):
 shared.reject(kwargs)
 if phase not in ["prefill","decode"]:raise ValueError(phase)
 if q.device.type!="cpu" or q.ndim!=4 or q.shape[0]!=1 or q.shape[-1]!=128 or q.dtype!=torch.bfloat16:raise ValueError("CPU BF16 [1,T,H,128]")
 if k.shape!=q.shape or v.shape!=q.shape or k.dtype!=q.dtype or v.dtype!=q.dtype:raise ValueError("QKV shape/dtype")
 if cu is None:raise ValueError("Explicit sequence boundaries")
 if scale is not None and scale!=128**-.5:raise NotImplementedError("Default query scale only")
 T,H=q.shape[1:3]
 gate,b=shared.prepare(g,beta,T,H,A_log=A_log,dt_bias=dt_bias,lower_bound=lower_bound,beta_is_raw=beta_is_raw)
 idx=indices.to(torch.int32).contiguous();boundaries=cu.to(torch.int32).contiguous()
 out,_=selected_runtime.forward(q[0],k[0],v[0],gate,b,states,idx,boundaries,phase=phase)
 return out.unsqueeze(0)
def cpu_chunk_kda(q,k,v,g,beta,*,initial_state,initial_state_indices,use_qk_l2norm_in_kernel=True,cu_seqlens=None,A_log=None,dt_bias=None,lower_bound=None,beta_is_raw=False,output_intermediate_states=False,track_state=None,track_chunk_idx=None,scale=None,chunk_indices=None,chunk_offsets=None,**kwargs):
 if not use_qk_l2norm_in_kernel:raise NotImplementedError("Native QK normalization required")
 shared.reject(dict(output_intermediate_states=output_intermediate_states,track_state=track_state,track_chunk_idx=track_chunk_idx,**kwargs))
 out=execute(q,k,v,g,beta,states=initial_state,indices=initial_state_indices,cu=cu_seqlens,A_log=A_log,dt_bias=dt_bias,lower_bound=lower_bound,beta_is_raw=beta_is_raw,scale=scale,phase="prefill")
 return out,None
def cpu_decode(self,q,k,v,a,b,*,A_log,dt_bias,ssm_states,cache_indices,query_start_loc,lower_bound=None,**kwargs):
 return execute(q,k,v,a,b,states=ssm_states,indices=cache_indices,cu=query_start_loc,A_log=A_log,dt_bias=dt_bias,lower_bound=lower_bound,beta_is_raw=True,phase="decode",**kwargs)
def install():
 """Patch only the importing process, explicitly before starting inference."""
 from sglang.srt.layers.attention.linear.kernels import kda_triton
 selected_runtime.load()
 kda_triton.chunk_kda=cpu_chunk_kda
 kda_triton.TritonKDAKernel.decode=cpu_decode
 kda_triton.TritonKDAKernel.target_verify=shared.unsupported_verify
 kda_triton.TritonKDAKernel.supports_track_state_snapshot=False
 return kda_triton.TritonKDAKernel()
