"""Process-local SGLang CPU KDA adapter with explicit naive/AMX implementations.
Gate activation, metadata handling and output ownership are shared.
Importing this module never patches a running server; install() is explicit.
"""
from pathlib import Path
import os,torch
IMPLEMENTATION=os.environ.get("AMX_KIMI_KDA_IMPL","gpu_naive")
if IMPLEMENTATION not in ["gpu_naive","amx_C64","amx_C32"]:raise ValueError(IMPLEMENTATION)
_loaded=False
def load():
 global _loaded
 if _loaded:return
 if not Path("/.dockerenv").exists():raise RuntimeError("Docker required")
 torch.ops.load_library("/workspace/.cache/torch_extensions/kda_gpu_port_v5_20261111/kda_gpu_port_v5.so")
 torch.ops.load_library("/workspace/.cache/torch_extensions/kda_flow/kda_flow.so")
 _loaded=True
def reject(options):
 for name,value in options.items():
  if value is not None and value is not False:
   raise NotImplementedError("CPU adapter does not implement "+name+"; state was not modified")
def prepare(g,beta,T,H,*,A_log=None,dt_bias=None,lower_bound=None,beta_is_raw=False):
 # This exact preparation is shared by naive and AMX arms.
 gate=g.float().reshape(T,H,128)
 if A_log is not None:
  if A_log.numel()!=H:raise ValueError("A_log requires one value per head")
  if dt_bias is not None:
   if dt_bias.numel()!=H*128:raise ValueError("dt_bias shape")
   gate=gate+dt_bias.float().reshape(1,H,128)
  factor=A_log.float().reshape(1,H,1).exp()
  if lower_bound is not None:
   if not -5<=lower_bound<0:raise ValueError("gate bound in [-5,0)")
   gate=lower_bound*torch.sigmoid(factor*gate)
  else:gate=-factor*torch.nn.functional.softplus(gate)
 elif dt_bias is not None or lower_bound is not None:raise ValueError("raw gate parameters require A_log")
 b=beta.float().reshape(T,H);b=b.sigmoid() if beta_is_raw else b
 return gate.contiguous(),b.contiguous()
def execute(q,k,v,g,beta,*,states,indices,cu,A_log=None,dt_bias=None,lower_bound=None,beta_is_raw=False,scale=None,phase="prefill",implementation=None,**kwargs):
 reject(kwargs);load()
 chosen=implementation or IMPLEMENTATION
 if chosen not in ["gpu_naive","amx_C64","amx_C32"]:raise ValueError(chosen)
 if phase not in ["prefill","decode"]:raise ValueError(phase)
 if q.device.type!="cpu" or q.ndim!=4 or q.shape[0]!=1 or q.shape[-1]!=128 or q.dtype!=torch.bfloat16:raise ValueError("CPU BF16 [1,T,H,128]")
 if k.shape!=q.shape or v.shape!=q.shape or k.dtype!=q.dtype or v.dtype!=q.dtype:raise ValueError("QKV shape/dtype")
 if cu is None:raise ValueError("explicit sequence boundaries")
 if scale is not None and scale!=128**-.5:raise NotImplementedError("default scale only")
 T,H=q.shape[1:3];gate,b=prepare(g,beta,T,H,A_log=A_log,dt_bias=dt_bias,lower_bound=lower_bound,beta_is_raw=beta_is_raw)
 idx=indices.to(torch.int32).contiguous();boundaries=cu.to(torch.int32).contiguous()
 if phase=="decode" and bool(((boundaries[1:]-boundaries[:-1])>1).any()):raise NotImplementedError("this adapter's decode contract is one token per request")
 if chosen=="gpu_naive":
  out,_=torch.ops.kda_gpu_port_v5.core(q[0],k[0],v[0],gate,b,states,idx,boundaries,64,True,phase=="prefill")
 else:
  C=64 if chosen=="amx_C64" else 32
  lengths=(boundaries[1:]-boundaries[:-1]).tolist();slots=idx.tolist()
  positive=[L for L,slot in zip(lengths,slots) if slot>=0 and L>0]
  balanced=phase=="prefill" and positive and len(positive)*H>torch.get_num_threads() and max(positive)>=2*min(positive)
  op=torch.ops.kda_flow.balanced if balanced else torch.ops.kda_flow.reference
  # Match the explicitly selected phase; tiny extend remains prefill here.
  out,_=op(q[0],k[0],v[0],gate,b,states,idx,boundaries,C,8 if phase=="prefill" else 2,31)
 return out.unsqueeze(0)
def cpu_chunk_kda(q,k,v,g,beta,*,initial_state,initial_state_indices,use_qk_l2norm_in_kernel=True,cu_seqlens=None,A_log=None,dt_bias=None,lower_bound=None,beta_is_raw=False,output_intermediate_states=False,track_state=None,track_chunk_idx=None,scale=None,chunk_indices=None,chunk_offsets=None,**kwargs):
 if not use_qk_l2norm_in_kernel:raise NotImplementedError("QK normalization required")
 reject(dict(output_intermediate_states=output_intermediate_states,track_state=track_state,track_chunk_idx=track_chunk_idx,**kwargs))
 # SGLang extend consumes (attention output, optional intermediate states).
 # Canonical state is updated in place; snapshots are unsupported here.
 out=execute(q,k,v,g,beta,states=initial_state,indices=initial_state_indices,cu=cu_seqlens,A_log=A_log,dt_bias=dt_bias,lower_bound=lower_bound,beta_is_raw=beta_is_raw,scale=scale,phase="prefill")
 return out,None
def cpu_decode(self,q,k,v,a,b,*,A_log,dt_bias,ssm_states,cache_indices,query_start_loc,lower_bound=None,**kwargs):
 return execute(q,k,v,a,b,states=ssm_states,indices=cache_indices,cu=query_start_loc,A_log=A_log,dt_bias=dt_bias,lower_bound=lower_bound,beta_is_raw=True,phase="decode",**kwargs)
def unsupported_verify(self,*args,**kwargs):raise NotImplementedError("speculative verification/snapshots are outside this adapter; state was not modified")
def install():
 from sglang.srt.layers.attention.linear.kernels import kda_triton
 load();kda_triton.chunk_kda=cpu_chunk_kda
 kda_triton.TritonKDAKernel.decode=cpu_decode
 kda_triton.TritonKDAKernel.target_verify=unsupported_verify
 kda_triton.TritonKDAKernel.supports_track_state_snapshot=False
 return kda_triton.TritonKDAKernel()
