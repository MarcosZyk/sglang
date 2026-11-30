"""Small geometry sweep for direct convolution scheduling."""
from pathlib import Path
import hashlib,json,random,statistics,sys,time
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
sys.path.insert(0,str(ROOT/"research/kda_system"))
from balanced_affinity import configure,verify
cpus=configure(64)
import torch
torch.set_num_threads(64);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
verify(64,cpus)
receipt=json.loads((ROOT/".cache/torch_extensions/kda_short_conv_20261127/receipt.json").read_text())
binary=ROOT/receipt["binary"]
assert hashlib.sha256(binary.read_bytes()).hexdigest()==receipt["binary_sha256"]
torch.ops.load_library(str(binary))
torch.manual_seed(20261127)
C,W=12288,4
def make(lengths,state_type,pad=0):
 T=sum(lengths);B=len(lengths)
 x=(torch.randn(T,C)*.2).to(torch.bfloat16).T
 if pad:
  padded=torch.empty_strided((C,T),(1,C+pad),dtype=torch.bfloat16)
  padded.copy_(x);x=padded
 weight=(torch.randn(C,W)*.1).T.contiguous()
 bias=torch.empty(0,dtype=torch.float32)
 state=(torch.randn(B+1,W-1,C)*.2).to(state_type).transpose(-1,-2)
 flags=torch.zeros(B,dtype=torch.bool)
 ids=torch.arange(B,dtype=torch.int32)
 cu=torch.tensor([0]+[sum(lengths[:i]) for i in range(1,B+1)],dtype=torch.int32)
 return x,weight,bias,state,flags,ids,cu
def sweep_prefill(name,lengths,state_type,pad=0):
 x,w,bias,base,flags,ids,cu=make(lengths,state_type,pad)
 options=[1,2,4,8,16,32,64,128]
 results={g:[] for g in options}
 for trial in range(5):
  order=options.copy();random.Random(20261127+trial).shuffle(order)
  for g in order:
   state=base.clone()
   t0=time.perf_counter_ns()
   y=torch.ops.kda_short_conv.prefill(x,w,bias,state,flags,ids,cu,g)
   if trial>=1:results[g].append((time.perf_counter_ns()-t0)/1e6)
 print("PREFILL_GRAIN",name,{"tokens":sum(lengths),"channels":C,"input_stride":x.stride(1),"state":str(state_type),
      "median_ms":{str(g):round(statistics.median(v),3) for g,v in results.items()}},flush=True)
for name,lengths,typ in [
 ("K3_chat",[256],torch.float32),
 ("K3_large",[1024],torch.float32),
 ("K3_ragged",[64,384],torch.float32),
 ("A3B_B1",[1286],torch.bfloat16),
 ("A3B_B4",[1286,1286,1286,238],torch.bfloat16),
]:sweep_prefill(name,lengths,typ)
sweep_prefill("A3B_S_B1_padded",[326],torch.bfloat16,288)
sweep_prefill("A3B_B1_padded",[1286],torch.bfloat16,288)
sweep_prefill("A3B_B4_padded",[1286,1286,1286,238],torch.bfloat16,288)
def sweep_decode(batch,pad=0):
 x,w,bias,base,flags,ids,cu=make([1]*batch,torch.bfloat16)
 token=(torch.randn(batch,C)*.2).to(torch.bfloat16)
 if pad:
  padded=torch.empty_strided((batch,C),(C+pad,1),dtype=torch.bfloat16)
  padded.copy_(token);token=padded
 options=[64,128,256,512,1024,2048,4096,16384,65536]
 results={g:[] for g in options}
 for trial in range(5):
  order=options.copy();random.Random(473+trial).shuffle(order)
  for g in order:
   state=base.clone()
   t0=time.perf_counter_ns()
   for _ in range(20):
    y=torch.ops.kda_short_conv.decode(token,w,bias,state,ids,g)
   if trial>=1:results[g].append((time.perf_counter_ns()-t0)/1e6/20)
 print("DECODE_GRAIN",batch,{"input_stride":token.stride(0),"median_ms_per_call":{str(g):round(statistics.median(v),4) for g,v in results.items()}},flush=True)
for b in (1,4,8):sweep_decode(b)
for b in (4,8):sweep_decode(b,288)
