"""Validate the common full-team gate projection without model loads or timings."""
from pathlib import Path
import argparse,hashlib,json,os,sys
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("--dest",required=True);args=p.parse_args()
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1)
PACKAGE=Path(__file__).resolve().parent.parent
torch.ops.load_library(str(PACKAGE/"build/native/kda_gate_projection/kda_gate_projection.so"))
op=torch.ops.kda_gate_projection;checks=[]
for seed in (42,73):
 gen=torch.Generator().manual_seed(seed)
 weight=torch.randn(2,4096,128,generator=gen,dtype=torch.bfloat16)
 packed=op.pack(weight)
 for B in (1,2,4,8,16):
  storage=torch.randn(B,12576,generator=gen,dtype=torch.bfloat16)
  x=storage[:,12320:].view(B,2,128).transpose(0,1)
  reference=torch.bmm(x,weight.transpose(1,2))
  out=torch.empty_like(reference);result=op.forward(x,packed,out)
  equal=torch.equal(reference,result)
  checks.append({"seed":seed,"batch":B,"input_strides":list(x.stride()),
   "bitwise_equal":equal,"mismatches":int((reference!=result).sum()),
   "max_abs_error":float((reference.float()-result.float()).abs().max()),
   "caller_buffer_reused":result.data_ptr()==out.data_ptr()})
  assert equal and checks[-1]["caller_buffer_reused"],checks[-1]
dest=Path(args.dest);dest.parent.mkdir(parents=True,exist_ok=True)
dest.write_text(json.dumps({"complete":True,"model_loads":0,"performance_samples":0,
 "checks":checks,"source_sha256":hashlib.sha256((PACKAGE/"native/decode_projection.cpp").read_bytes()).hexdigest(),
 "binary_sha256":hashlib.sha256((PACKAGE/"build/native/kda_gate_projection/kda_gate_projection.so").read_bytes()).hexdigest()},indent=2)+"\n")
print("GATE_PROJECTION_VALIDATED",len(checks),flush=True)
