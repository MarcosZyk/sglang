"""Numerical tests, including independent FP64 recurrence. Docker only."""
from common import *
import argparse,time
p=argparse.ArgumentParser();p.add_argument("--seed",type=int,default=31);args=p.parse_args()
records=[]
def oracle(f,cs,state):
 idx=f["idx"];H=32;D=128;B=f["B"];C=3*H*D
 out=torch.zeros(B,H*D,dtype=torch.bfloat16)
 # FP64 arithmetic, explicit GPU BF16 boundaries.
 for n in range(B):
  slot=int(idx[n])
  if slot<0:continue
  hist=cs[slot].double();x=f["x"][n].double()
  val=(hist*f["cw"][:,:3].double()).sum(1)+x*f["cw"][:,3].double()
  if f["cb"] is not None:val=val+f["cb"].double()
  conv=(val*val.sigmoid()).bfloat16().double()
  cs[slot,:,:2]=cs[slot,:,1:].clone();cs[slot,:,2]=f["x"][n].to(cs.dtype)
  q=conv[:H*D].view(H,D);k=conv[H*D:2*H*D].view(H,D);v=conv[2*H*D:].view(H,D)
  q=q/(q.square().sum(1,keepdim=True)+1e-6).sqrt()/(D**.5)
  k=k/(k.square().sum(1,keepdim=True)+1e-6).sqrt()
  raw=f["g"][n].double().view(H,D)+f["dt"].double().view(H,D)
  factor=f["al"].double().exp().view(H,1)
  gate=-factor*torch.nn.functional.softplus(raw) if f["lower"]!=f["lower"] else f["lower"]*(raw*factor).sigmoid()
  s=state[slot]*gate.exp().unsqueeze(1)
  pred=(s*k.unsqueeze(1)).sum(2)
  delta=(v-pred)*f["b"][n].double().sigmoid().unsqueeze(1)
  s=s+delta.unsqueeze(2)*k.unsqueeze(1);state[slot]=s
  core=(s*q.unsqueeze(1)).sum(2).bfloat16().double()
  result=core/(core.square().mean(1,keepdim=True)+f["eps"]).sqrt()
  if f["nw"] is not None:result=result*f["nw"].double()
  if f["nb"] is not None:result=result+f["nb"].double()
  result=result*f["ng"][n].double().view(H,D).sigmoid()
  out[n]=result.flatten().bfloat16()
 return out

# Legacy is historical only, not the design denominator.
os.environ.setdefault("AMX_KDA_AB_CONTROL","/tmp/decode_control_unused")
sys.path.insert(0,str(ROOT/"research/kda_system/gpu_graph_ab_v2_20261201"))
import runtime_ab
runtime_ab.load()
for B in (1,2,4,8,16):
 for safe in (False,True):
  for dtype in (torch.float32,torch.bfloat16):
   f=fixture(B,args.seed,csdtype=dtype,optional=not safe);f["lower"]=-5. if safe else float("nan")
   if B>1:f["idx"][-1]=-1
   # Verify all designs over 32 consecutive state updates.
   snapshots={}
   for name in CONFIGS:
    if name=="Team64" and B!=1:continue
    reset(f)
    for step in range(32):run(f,name)
    snapshots[name]=(f["out"].clone(),f["state"].clone(),f["cs"].clone())
   baseline=snapshots["Base"]
   for name,(output,state,cs) in snapshots.items():
    row={"B":B,"safe":safe,"conv_dtype":str(dtype),"name":name,
     "output_vs_base":error(output,baseline[0]),"state_vs_base":error(state,baseline[1]),
     "conv_bitwise":torch.equal(cs,baseline[2])}
    assert row["conv_bitwise"] and row["state_vs_base"]["nrms"]<2e-6,row
    if name!="FuseNoRound":assert row["output_vs_base"]["nrms"]<.002,row
    assert torch.isfinite(output).all() and torch.isfinite(state).all()
    records.append(row)
   reset(f)
   # Independent FP64 oracle at one step and recurrent 32-step horizon.
   oc=f["cs"].clone();os_=f["state"].double().clone()
   for step in range(32):ref=oracle(f,oc,os_)
   row={"B":B,"safe":safe,"conv_dtype":str(dtype),"name":"FP64_32step",
    "output_vs_base":error(baseline[0],ref),"state_vs_base":error(baseline[1],os_),
    "conv_bitwise":torch.equal(baseline[2],oc)}
   # BF16 conv boundary may flip a rare tie between FP32 and FP64 oracle.
   assert row["output_vs_base"]["nrms"]<.006 and row["state_vs_base"]["nrms"]<.004,row
   records.append(row)
   # Compare active legacy without unsupported -1; one-step FP32 states.
   if dtype==torch.float32 and not safe:
    f["idx"]=torch.arange(1,B+1,dtype=torch.int64);reset(f);run(f,"Base")
    bo=f["out"].clone();bs=f["state"].clone();bc=f["cs"].clone();reset(f)
    cu=torch.arange(B+1,dtype=torch.int32);prefix=torch.zeros(B,dtype=torch.int32)
    output,_=torch.ops.kda_graph_ab_v2.forward(f["x"],f["g"],f["b"],f["ng"],f["cw"],f["cb"],f["al"],f["dt"],
     f["nw"],f["nb"],f["cs"],f["state"],f["idx"],cu,prefix,f["lower"],f["eps"],True,1,False)
    row={"B":B,"name":"Legacy_active_1step","output_vs_base":error(output,bo),
     "state_vs_base":error(f["state"],bs),"conv_bitwise":torch.equal(f["cs"],bc)}
    assert row["output_vs_base"]["nrms"]<.002 and row["state_vs_base"]["nrms"]<1e-5 and row["conv_bitwise"],row
    records.append(row)
   print("VALIDATED",B,safe,dtype,flush=True)
# Threshold/underflow extremes and cache-slot validation.
f=fixture(2,args.seed)
f["g"].fill_(100);f["g"][0,:8]=torch.tensor([-100,-25,-1,0,1,19.99,20.01,100],dtype=torch.bfloat16)
f["dt"].zero_();f["packed"]=op.pack(f["cw"],f["cb"],f["al"],f["dt"],f["nw"],f["nb"])
for lower in (float("nan"),-5.):
 f["lower"]=lower
 for name in CONFIGS:
  if name=="Team64":continue
  reset(f);run(f,name);assert torch.isfinite(f["out"]).all() and torch.isfinite(f["state"]).all()
for bad in (torch.tensor([1,1]),torch.tensor([-2,1]),torch.tensor([1,99])):
 f["idx"]=bad
 try:run(f,"Base")
 except RuntimeError:pass
 else:raise AssertionError("invalid slots accepted")
dest=ROOT/"reports/kda_system/decode_custom_20261202";dest.mkdir(parents=True,exist_ok=True)
result={"complete":True,"seed":args.seed,"affinity":affinity,"records":records,"count":len(records),
 "receipt":json.loads((ROOT/".cache/torch_extensions/kda_decode_custom_20261202/receipt.json").read_text()),
 "inactive_policy":"slot -1 returns zero output and does not update state; serving uses active slots only"}
(dest/f"validation_{args.seed}.json").write_text(json.dumps(result,indent=2)+"\n")
print("VALIDATION_COMPLETE",len(records),flush=True)
