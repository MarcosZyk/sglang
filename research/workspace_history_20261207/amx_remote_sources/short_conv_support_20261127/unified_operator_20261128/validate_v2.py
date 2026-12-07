"""Compare the single-entry C++ operator with the existing staged CPU path."""
from pathlib import Path
import hashlib
import json
import math
import os
import torch

assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
OUT=ROOT/"reports/kda_system/short_conv_support_20261127/unified_operator_20261128"
OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(16)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
for rel in (
    ".cache/torch_extensions/kda_short_conv_20261127/kda_short_conv_20261127.so",
    ".cache/torch_extensions/kda_gpu_tuned_pad_20261112/kda_gpu_tuned_pad.so",
    ".cache/torch_extensions/kda_cache_20261111/kda_cache.so",
    ".cache/torch_extensions/kda_unified_cpu_v2_20261128/kda_unified_cpu_v2_20261128.so",
):
    torch.ops.load_library(str(ROOT/rel))
params=json.loads((ROOT/"reports/kda_system/gpu_parameter_tuning_20261112/SELECTED_PARAMETERS.json").read_text())["parameters"]
assert params==dict(chunk=64,state_tile=64,output_tile=128,dot_n=64,inverse_padding=16)

def reference(mixed,raw_g,raw_b,norm_g,weight,bias,A_log,dt_bias,norm_weight,norm_bias,
              conv_state,kda_state,idx,cu,prefix,lower_bound,eps,is_decode,core_variant):
    T,C=mixed.shape
    H=C//(3*128)
    packed=weight.T.contiguous()
    conv_bias=torch.empty(0,dtype=torch.float32) if bias is None else bias
    if is_decode:
        grain=T*C+1 if T<=3 else (64 if T==4 else 256)
        qkv=torch.ops.kda_short_conv.decode(mixed,packed,conv_bias,conv_state,idx,grain)
    else:
        x=mixed.T
        grain=1 if x.stride(1)>C and T<=2048 else max(1,T//min(torch.get_num_threads(),64))
        qkv=torch.ops.kda_short_conv.prefill(x,packed,conv_bias,conv_state,prefix>0,idx,cu,grain).T
    owned=not is_decode and (idx.numel()>1 or bool((prefix>0).any()))
    gate=raw_g.float().reshape(T,H,128)
    db=dt_bias.float().reshape(1,H,128)
    factor=A_log.float().reshape(1,H,1).exp()
    if owned:
        gate.add_(db)
        if math.isnan(lower_bound):
            gate=torch.nn.functional.softplus(gate)
            gate.mul_(-factor)
        else:
            gate.mul_(factor).sigmoid_().mul_(lower_bound)
    else:
        gate=gate+db
        gate=-factor*torch.nn.functional.softplus(gate) if math.isnan(lower_bound) else lower_bound*torch.sigmoid(factor*gate)
    beta=raw_b.float().reshape(T,H).sigmoid()
    q=qkv[:,:H*128].view(T,H,128)
    k=qkv[:,H*128:2*H*128].view(T,H,128)
    v=qkv[:,2*H*128:].view(T,H,128)
    if core_variant==0:
        core,_=torch.ops.kda_gpu_tuned_pad.core(
            q,k,v,gate.contiguous(),beta.contiguous(),kda_state,idx.int().contiguous(),cu.int().contiguous(),
            params["chunk"],True,not is_decode,params["state_tile"],params["output_tile"],params["dot_n"],params["inverse_padding"])
    else:
        lengths=(cu[1:]-cu[:-1]).tolist()
        positive=[n for n,slot in zip(lengths,idx.tolist()) if n>0 and slot>=0]
        balanced=bool(not is_decode and positive and len(positive)*H>torch.get_num_threads()
                      and max(positive)>=2*min(positive))
        op=torch.ops.kda_cache.balanced if balanced else torch.ops.kda_cache.reference
        core,_=op(q,k,v,gate.contiguous(),beta.contiguous(),kda_state,
                  idx.int().contiguous(),cu.int().contiguous(),32,2 if is_decode else 7,447)
    x=core.unsqueeze(0)
    xf=x.float()
    xf2=x.float()
    mean=(xf2*xf2).mean(-1,keepdim=True)
    normalized=xf*(mean+eps).rsqrt()
    if norm_weight is not None: normalized=normalized*norm_weight.float()
    if norm_bias is not None: normalized=normalized+norm_bias.float()
    return (normalized*norm_g.reshape(1,T,H,128).float().sigmoid()).to(core.dtype).reshape(T,H*128)

def errors(got,ref):
    d=got.double()-ref.double()
    return dict(bitwise=bool(torch.equal(got,ref)),max_abs=float(d.abs().max()),
                normalized_rms=float(d.square().mean().sqrt()/ref.double().square().mean().sqrt().clamp_min(1e-12)))

def run_case(name,lengths,H=2,lower_bound=float("nan"),prefixes=None,decode=False,
             conv_dtype=torch.bfloat16,strided=False,with_bias=True,core_variant=0,width=4):
    T=sum(lengths);C=3*H*128;W=width
    torch.manual_seed(20261128+T+H)
    if strided:
        parent=torch.randn(T,C+32,dtype=torch.bfloat16)
        mixed=parent[:,:C]
    else:
        mixed=torch.randn(T,C,dtype=torch.bfloat16)
    raw_g=torch.randn(T,H*128,dtype=torch.bfloat16)
    raw_b=torch.randn(T,H,dtype=torch.bfloat16)
    norm_g=torch.randn(T,H*128,dtype=torch.bfloat16)
    weight=torch.randn(C,W,dtype=torch.float32)*.02
    bias=torch.randn(C,dtype=torch.float32)*.01 if with_bias else None
    A_log=torch.randn(H,dtype=torch.float32)*.1
    dt_bias=torch.randn(H*128,dtype=torch.float32)*.1
    norm_weight=torch.randn(128,dtype=torch.bfloat16)*.05+1
    norm_bias=torch.randn(128,dtype=torch.bfloat16)*.01
    initial_conv=torch.randn(len(lengths)+2,C,W-1,dtype=conv_dtype)*.05
    initial_kda=torch.randn(len(lengths)+2,H,128,128,dtype=torch.float32)*.01
    idx=torch.arange(len(lengths),dtype=torch.int32)
    cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32)
    prefix=torch.tensor(prefixes if prefixes is not None else [0]*len(lengths),dtype=torch.int32)
    bc=initial_conv.clone();bk=initial_kda.clone()
    rc=initial_conv.clone();rk=initial_kda.clone()
    ref=reference(mixed,raw_g,raw_b,norm_g,weight,bias,A_log,dt_bias,norm_weight,norm_bias,
                  rc,rk,idx,cu,prefix,lower_bound,1e-6,decode,core_variant)
    got,times=torch.ops.kda_unified_cpu_v2.forward(
        mixed,raw_g,raw_b,norm_g,weight,bias,A_log,dt_bias,norm_weight,norm_bias,
        bc,bk,idx,cu,prefix,lower_bound,1e-6,decode,core_variant,True)
    result=dict(case=name,core_variant=core_variant,width=W,lengths=lengths,H=H,lower_bound=lower_bound if math.isfinite(lower_bound) else None,
                decode=decode,output=errors(got,ref),conv_state=errors(bc,rc),kda_state=errors(bk,rk),
                phase_ms=[float(z) for z in times.tolist()])
    assert result["conv_state"]["bitwise"] and result["kda_state"]["bitwise"],result
    assert result["output"]["bitwise"],result
    assert len(result["phase_ms"])==5 and min(result["phase_ms"])>=0
    if name=="prefill_B1_small":
        uc=initial_conv.clone();uk=initial_kda.clone()
        plain,optional_times=torch.ops.kda_unified_cpu_v2.forward(
            mixed,raw_g,raw_b,norm_g,weight,bias,A_log,dt_bias,norm_weight,norm_bias,
            uc,uk,idx,cu,prefix,lower_bound,1e-6,decode,core_variant,False)
        assert optional_times is None
        assert torch.equal(plain,got) and torch.equal(uc,bc) and torch.equal(uk,bk)
        result["unprofiled_match"]=True
    return result

rows=[]
for variant in (0,1):
    rows.extend([
        run_case("prefill_B1_small",[17],H=2,strided=True,core_variant=variant),
        run_case("prefill_B2_prefix_safe",[65,33],H=2,prefixes=[0,7],lower_bound=-5.,conv_dtype=torch.float32,core_variant=variant),
        run_case("prefill_A3B_B1",[1286],H=32,strided=True,with_bias=False,core_variant=variant),
        run_case("prefill_A3B_B4_first",[1286,1286,1286,238],H=32,with_bias=False,core_variant=variant),
        run_case("prefill_W3_prefix",[9,7],H=2,width=3,prefixes=[0,2],core_variant=variant),
        run_case("decode_W5",[1,1],H=2,decode=True,width=5,core_variant=variant),
        run_case("decode_B2",[1,1],H=2,decode=True,core_variant=variant),
        run_case("decode_A3B_B4",[1,1,1,1],H=32,decode=True,with_bias=False,core_variant=variant),
    ])
receipt=dict(complete=True,rows=rows,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             binary_sha256=hashlib.sha256((ROOT/".cache/torch_extensions/kda_unified_cpu_v2_20261128/kda_unified_cpu_v2_20261128.so").read_bytes()).hexdigest())
(OUT/"validation_v2.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("UNIFIED_VALIDATION_COMPLETE",len(rows),flush=True)
