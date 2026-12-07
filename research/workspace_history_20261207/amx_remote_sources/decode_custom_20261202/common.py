from pathlib import Path
import os,sys,json,hashlib
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"research/kda_system"))
from balanced_affinity import configure,verify
cpus=configure(64)
if os.environ.get("AMX_DECODE_OMP_WAIT_POLICY"):
 assert os.environ["AMX_DECODE_OMP_WAIT_POLICY"] in ("ACTIVE","PASSIVE")
 os.environ["OMP_WAIT_POLICY"]=os.environ["AMX_DECODE_OMP_WAIT_POLICY"]
import torch
torch.set_num_threads(64);torch.set_num_interop_threads(1)
affinity=verify(64,cpus)
torch.ops.load_library(str(ROOT/".cache/torch_extensions/kda_decode_custom_20261202/kda_decode_custom_20261202.so"))
op=torch.ops.kda_decode_custom
CONFIGS={"Base":(0,0,1,True),"Row1":(1,0,1,True),"Alg1":(1,2,1,True),
 "Row2":(1,0,2,True),"Alg2":(1,2,2,True),
 "FuseRow1":(2,0,1,True),"FuseAlg1":(2,2,1,True),
 "FuseRow2":(2,0,2,True),"FuseAlg2":(2,2,2,True),
 "FuseNoRound":(2,2,2,False),"Team64":(3,2,2,True)}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fixture(B,seed=31,csdtype=torch.float32,optional=True):
 gen=torch.Generator().manual_seed(seed)
 rand=lambda *s:torch.randn(*s,generator=gen)
 H=32;D=128;C=3*H*D;pool=B+2
 # Storage layout matches serving cache.conv[0].transpose(-1,-2).
 cs=(rand(pool,3,C)*.1).to(csdtype).transpose(1,2)
 state=rand(pool,H,D,D)*.02
 # Non-contiguous projected views must work without per-step copies.
 projected=rand(B,C+H*D+H+H*D).bfloat16()
 x=projected[:,:C];g=projected[:,C:C+H*D];b=projected[:,C+H*D:C+H*D+H];ng=projected[:,-H*D:]
 cw=rand(C,4)*.2;cb=rand(C)*.03 if optional else None
 al=rand(H)*.1-1;dt=rand(H*D)*.1-1
 nw=rand(D)*.1+1 if optional else None;nb=rand(D)*.01 if optional else None
 idx=torch.arange(1,B+1,dtype=torch.int64)
 packed=op.pack(cw,cb,al,dt,nw,nb)
 qkv=torch.empty(B,C,dtype=torch.bfloat16);core=torch.empty(B,H,D,dtype=torch.bfloat16);out=torch.empty(B,H*D,dtype=torch.bfloat16)
 return dict(B=B,H=H,D=D,C=C,x=x,g=g,b=b,ng=ng,cw=cw,cb=cb,al=al,dt=dt,nw=nw,nb=nb,
  cs=cs,state=state,idx=idx,packed=packed,qkv=qkv,core=core,out=out,
  initial_cs=cs.clone(),initial_state=state.clone(),lower=float("nan"),eps=1e-5)
def run(f,name,profile=False):
 mode,style,unroll,preserve=CONFIGS[name]
 return op.forward(f["x"],f["g"],f["b"],f["ng"],f["packed"],f["cs"],f["state"],f["idx"],
 f["qkv"],f["core"],f["out"],f["lower"],f["eps"],mode,style,unroll,preserve,profile)
def reset(f):
 f["cs"].copy_(f["initial_cs"]);f["state"].copy_(f["initial_state"])
def error(a,b):
 a=a.double();b=b.double()
 return {"nrms":((a-b).square().mean().sqrt()/(b.square().mean().sqrt()+1e-30)).item(),
 "max_abs":(a-b).abs().max().item()}
