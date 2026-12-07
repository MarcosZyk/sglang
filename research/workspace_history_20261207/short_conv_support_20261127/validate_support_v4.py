"""Semantic checks and paired operator pilot; run inside Docker."""
from pathlib import Path
import argparse, hashlib, json, math, random, statistics, sys, time
assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
sys.path.insert(0, str(ROOT / "research/kda_system"))
from balanced_affinity import configure, verify
cpus = configure(64)
import torch
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
verify(64, cpus)
sys.path.insert(0, str(ROOT / "research/kda_system/kimi_cpu_plugin"))
import fp32_conv
receipt = json.loads((ROOT / ".cache/torch_extensions/kda_short_conv_support_v4_20261127/receipt.json").read_text())
binary = ROOT / receipt["binary"]
assert hashlib.sha256(binary.read_bytes()).hexdigest() == receipt["binary_sha256"]
torch.ops.load_library(str(binary))
parser = argparse.ArgumentParser()
parser.add_argument("--bench", action="store_true")
args = parser.parse_args()
torch.manual_seed(20261127)
records = []
def fixture(C,W,lengths,state_dtype,initial,bias):
    T=sum(lengths)
    x=(torch.randn(T,C,dtype=torch.float32)*.2).to(torch.bfloat16).T
    weight=torch.randn(C,W,dtype=torch.float32)*.1
    packed=weight.T.contiguous()
    bias_tensor=torch.randn(C,dtype=torch.float32)*.05 if bias else torch.empty(0,dtype=torch.float32)
    starts=torch.tensor([0]+[sum(lengths[:i]) for i in range(1,len(lengths)+1)],dtype=torch.int32)
    ids=torch.arange(len(lengths)-1,-1,-1,dtype=torch.int32)
    flags=torch.tensor(initial,dtype=torch.bool)
    states=(torch.randn(len(lengths)+1,W-1,C,dtype=torch.float32)*.2).to(state_dtype).transpose(-1,-2)
    return x,weight,packed,bias_tensor,states,flags,ids,starts
def ref_prefill(z,states):
    x,w,packed,bias,_,flags,ids,starts=z
    return fp32_conv.prefill(x,w,bias if bias.numel() else None,"silu",states,flags,ids,starts,(starts[1:]-starts[:-1]).tolist())
def new_prefill(z,states,grain=16):
    x,w,packed,bias,_,flags,ids,starts=z
    return torch.ops.kda_short_conv_v4.prefill(x,packed,bias,states,flags,ids,starts,grain,256)
def ref_decode(x,z,states):
    _,w,packed,bias,_,flags,ids,starts=z
    return fp32_conv.decode(x,states,w,bias if bias.numel() else None,"silu",ids)
def new_decode(x,z,states,grain=512):
    _,w,packed,bias,_,flags,ids,starts=z
    return torch.ops.kda_short_conv_v4.decode(x,packed,bias,states,ids,grain)
for W in (2,3,4,5):
 for lengths in ([1,2],[7,19],[32,65]):
  for state_dtype in (torch.bfloat16,torch.float32):
   for initial in ([False,False],[True,False],[True,True]):
    C=33 if W!=4 else 128
    z=fixture(C,W,lengths,state_dtype,initial,True)
    sr=z[4].clone();so=z[4].clone()
    ref=ref_prefill(z,sr);got=new_prefill(z,so,1)
    difference=(ref.float()-got.float()).abs()
    nrms=float(difference.square().mean().sqrt()/ref.float().square().mean().sqrt().clamp_min(1e-8))
    torch.testing.assert_close(got.float(),ref.float(),atol=.03125,rtol=.01)
    assert torch.equal(sr,so)
    max_decode=0.
    for step in range(4):
        token=(torch.randn(len(lengths),C,dtype=torch.float32)*.2).to(torch.bfloat16)
        refd=ref_decode(token,z,sr);gotd=new_decode(token,z,so,1)
        diff=float((refd.float()-gotd.float()).abs().max())
        max_decode=max(max_decode,diff)
        torch.testing.assert_close(gotd.float(),refd.float(),atol=.03125,rtol=.01)
        assert torch.equal(sr,so)
    records.append(dict(width=W,channels=C,lengths=lengths,state_dtype=str(state_dtype),
                        initial=initial,prefill_max_abs=float(difference.max()),
                        prefill_nrms=nrms,decode_max_abs=max_decode,state_exact=True))
for lengths,initial in (([1],[False]),([7,19],[True,False]),([4,17,1,33],[True,False,True,True])):
 for state_dtype in (torch.bfloat16,torch.float32):
  z=fixture(128,4,lengths,state_dtype,initial,True)
  x=torch.empty_strided(z[0].shape,(1,128+288),dtype=torch.bfloat16)
  x.copy_(z[0]);z=(x,)+z[1:]
  sr=z[4].clone();so=z[4].clone()
  ref=ref_prefill(z,sr);got=new_prefill(z,so,1)
  torch.testing.assert_close(got.float(),ref.float(),atol=.03125,rtol=.01)
  assert torch.equal(sr,so),(lengths,str(state_dtype),float((sr.float()-so.float()).abs().max()))
  difference=(ref.float()-got.float()).abs()
  records.append(dict(width=4,channels=128,lengths=lengths,
                      input_stride=x.stride(1),state_dtype=str(state_dtype),
                      initial=initial,prefill_max_abs=float(difference.max()),
                      prefill_nrms=float(difference.square().mean().sqrt()/ref.float().square().mean().sqrt().clamp_min(1e-8)),
                      decode_max_abs=0.,state_exact=True))
for B in (1,4,8):
 for state_dtype in (torch.bfloat16,torch.float32):
  C=128;z=fixture(C,4,[1]*B,state_dtype,[True]*B,True)
  sr=z[4].clone();so=z[4].clone();max_diff=0.
  for step in range(4):
   src=(torch.randn(B,C,dtype=torch.float32)*.2).to(torch.bfloat16)
   x=torch.empty_strided((B,C),(C+288,1),dtype=torch.bfloat16)
   x.copy_(src)
   refd=ref_decode(x,z,sr);gotd=new_decode(x,z,so,64)
   torch.testing.assert_close(gotd.float(),refd.float(),atol=.03125,rtol=.01)
   assert torch.equal(sr,so)
   max_diff=max(max_diff,float((gotd.float()-refd.float()).abs().max()))
  records.append(dict(width=4,channels=C,lengths=[1]*B,
                      decode_input_stride=C+288,state_dtype=str(state_dtype),
                      prefill_max_abs=0.,prefill_nrms=0.,decode_max_abs=max_diff,
                      state_exact=True))
print("VALIDATION",len(records),"cases",json.dumps(dict(max_prefill_abs=max(x["prefill_max_abs"] for x in records),
               max_prefill_nrms=max(x["prefill_nrms"] for x in records),
               max_decode_abs=max(x["decode_max_abs"] for x in records))),flush=True)
if args.bench:
    for name,lengths,pad in (("B1_1286",[1286],0),
                             ("B4_4096",[1286,1286,1286,238],0),
                             ("B4_4096_padded",[1286,1286,1286,238],288),
                             ("B4_ragged",[326,624,1286,1860],0),
                             ("K3_B1_4096",[4096],0)):
        z=fixture(12288,4,lengths,torch.bfloat16,[False]*len(lengths),False)
        if pad:
            x=torch.empty_strided(z[0].shape,(1,12288+pad),dtype=torch.bfloat16)
            x.copy_(z[0]);z=(x,)+z[1:]
        grain=1 if pad and sum(lengths)<=2048 else max(1,sum(lengths)//64)
        times={"reference":[],"direct":[]}
        for trial in range(7):
            order=["reference","direct"]
            random.Random(20261127+trial).shuffle(order)
            for arm in order:
                states=z[4].clone()
                t0=time.perf_counter_ns()
                out=ref_prefill(z,states) if arm=="reference" else new_prefill(z,states,grain)
                elapsed=(time.perf_counter_ns()-t0)/1e6
                if trial>=2: times[arm].append(elapsed)
        a=statistics.median(times["reference"]);d=statistics.median(times["direct"])
        print("PREFILL",name,dict(input_stride=z[0].stride(1),grain=grain,reference_ms=a,direct_ms=d,speedup=a/d),flush=True)
    for batch,pad in ((1,0),(4,0),(4,288),(8,0),(8,288)):
        z=fixture(12288,4,[1286]*batch,torch.bfloat16,[True]*batch,False)
        x=(torch.randn(batch,12288,dtype=torch.float32)*.2).to(torch.bfloat16)
        if pad:
            padded=torch.empty_strided((batch,12288),(12288+pad,1),dtype=torch.bfloat16)
            padded.copy_(x);x=padded
        times={"reference":[],"direct":[]}
        for trial in range(8):
            order=["reference","direct"]
            random.Random(20261127+trial).shuffle(order)
            for arm in order:
                states=z[4].clone()
                t0=time.perf_counter_ns()
                for step in range(30):
                    out=ref_decode(x,z,states) if arm=="reference" else new_decode(x,z,states,(batch*12288+1 if batch<=3 else (64 if batch==4 else 256)))
                elapsed=(time.perf_counter_ns()-t0)/1e6/30
                if trial>=2:times[arm].append(elapsed)
        a=statistics.median(times["reference"]);d=statistics.median(times["direct"])
        print("DECODE",batch,dict(input_stride=x.stride(0),grain=(batch*12288+1 if batch<=3 else (64 if batch==4 else 256)),reference_ms_per_call=a,direct_ms_per_call=d,speedup=a/d),flush=True)
