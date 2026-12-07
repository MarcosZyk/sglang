"""Explicit new-process installation of the frozen parameter-tuned GPU flow."""
from pathlib import Path
import hashlib,json,sys,torch
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"research/kda_system/gpu_naive_port_v5_20261111"))
import sglang_runtime_v2 as shared
_original_execute=shared.execute
_loaded=False
_parameters=None
def load():
    global _loaded,_parameters
    if _loaded:return
    if not Path("/.dockerenv").exists():raise RuntimeError("Docker required")
    selected=json.loads((ROOT/"reports/kda_system/gpu_parameter_tuning_20261112/SELECTED_PARAMETERS.json").read_text())
    binary=ROOT/".cache/torch_extensions/kda_gpu_tuned_pad_20261112/kda_gpu_tuned_pad.so"
    if hashlib.sha256(binary.read_bytes()).hexdigest()!=selected["binary_sha256"]:raise RuntimeError("Frozen tuned binary changed")
    torch.ops.load_library(str(binary));_parameters=selected["parameters"];_loaded=True
def execute(q,k,v,g,beta,*,states,indices,cu,A_log=None,dt_bias=None,lower_bound=None,beta_is_raw=False,scale=None,phase="prefill",implementation=None,**kwargs):
    shared.reject(kwargs);load()
    if phase not in ["prefill","decode"]:raise ValueError(phase)
    if q.device.type!="cpu" or q.ndim!=4 or q.shape[0]!=1 or q.shape[-1]!=128 or q.dtype!=torch.bfloat16:raise ValueError("CPU BF16 [1,T,H,128]")
    if k.shape!=q.shape or v.shape!=q.shape or k.dtype!=q.dtype or v.dtype!=q.dtype:raise ValueError("QKV shape/dtype")
    if cu is None:raise ValueError("explicit sequence boundaries")
    if scale is not None and scale!=128**-.5:raise NotImplementedError("default scale only")
    T,H=q.shape[1:3]
    gate,b=shared.prepare(g,beta,T,H,A_log=A_log,dt_bias=dt_bias,lower_bound=lower_bound,beta_is_raw=beta_is_raw)
    idx=indices.to(torch.int32).contiguous();boundaries=cu.to(torch.int32).contiguous()
    if phase=="decode" and bool(((boundaries[1:]-boundaries[:-1])>1).any()):raise NotImplementedError("one decode token per request")
    p=_parameters
    out,_=torch.ops.kda_gpu_tuned_pad.core(q[0],k[0],v[0],gate,b,states,idx,boundaries,
             p["chunk"],True,phase=="prefill",p["state_tile"],p["output_tile"],p["dot_n"],p["inverse_padding"])
    return out.unsqueeze(0)
def install():
    load()
    # Keep the actual SGLang extend method and the frozen shared wrappers.
    kernel=shared.install()
    shared.execute=execute
    return kernel
