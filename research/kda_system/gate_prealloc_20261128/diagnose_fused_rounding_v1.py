"""Inspect sparse BF16 output differences in the fused short convolution."""
from pathlib import Path
import torch
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
torch.ops.load_library(str(ROOT/".cache/torch_extensions/kda_short_conv_20261127/kda_short_conv_20261127.so"))
torch.ops.load_library(str(ROOT/".cache/torch_extensions/kda_short_conv_fused_v1_20261128/kda_short_conv_fused_v1_20261128.so"))
T,C=1286,12288
torch.manual_seed(20261128+T+C+4)
base=torch.randn((T,C+288),dtype=torch.bfloat16)
x=base[:,:C].T
w=torch.randn((4,C),dtype=torch.float32)*.02
bias=torch.empty(0,dtype=torch.float32)
state=torch.randn((1,C,3),dtype=torch.bfloat16)*.01
initial=torch.tensor([False])
idx=torch.tensor([0],dtype=torch.int32)
cu=torch.tensor([0,T],dtype=torch.int32)
ref=torch.ops.kda_short_conv.prefill(x,w,bias,state.clone(),initial,idx,cu,1)
got=torch.ops.kda_short_conv_fused_v1.prefill(x,w,bias,state.clone(),initial,idx,cu,1)
coords=(ref!=got).nonzero()
c=coords[:,0]; t=coords[:,1]
fast=t>=3
c=c[fast]; t=t[fast]
v=x[c,t-3].float()*w[0,c]
v=v+x[c,t-2].float()*w[1,c]
v=v+x[c,t-1].float()*w[2,c]
v=v+x[c,t].float()*w[3,c]
observed=ref[c,t]
forms={
    "torch_silu":torch.nn.functional.silu(v).to(torch.bfloat16),
    "torch_x_sigmoid":(v*torch.sigmoid(v)).to(torch.bfloat16),
    "torch_div":(v/(1+torch.exp(-v))).to(torch.bfloat16),
    "torch_mul_recip":(v*(1/(1+torch.exp(-v)))).to(torch.bfloat16),
}
print("MISMATCH_TOTAL",len(coords),"FAST",len(c),flush=True)
for name,a in forms.items():
    print(name,"matches_ref",int((a==observed).sum()),"matches_candidate",int((a==got[c,t]).sum()),flush=True)
print("SAMPLES",[(int(c[i]),int(t[i]),float(v[i]),float(observed[i]),float(got[c[i],t[i]])) for i in range(min(10,len(c)))],flush=True)
