"""Boundary, state reuse, asynchronous dependency and real-capture validation."""
from pathlib import Path
import argparse,json,random,subprocess,sys,time
assert Path("/.dockerenv").exists()
from common import ROOT,HERE,setup,exact,call,env_for,sha
p=argparse.ArgumentParser();p.add_argument("--cores",type=int);args=p.parse_args()
DEST=ROOT/"reports/kda_system/adaptive_core_20261204";DEST.mkdir(parents=True,exist_ok=True)
if args.cores is None:
 records=[]
 for n in (32,48,64,80):
  subprocess.run([sys.executable,str(HERE/"validate.py"),"--cores",str(n)],env=env_for(n),check=True,timeout=180)
  records.append(json.loads((DEST/f"validation_c{n}.json").read_text()))
 assert all(x["complete"] for x in records)
 (DEST/"validation.json").write_text(json.dumps({"complete":True,"cores":records},indent=2)+"\n")
 print("ADAPTIVE_VALIDATION_COMPLETE",flush=True)
 sys.exit()
n=args.cores;torch,workers,receipt,manifest=setup(n)
def error(a,b):
 a=a.double();b=b.double()
 return {"bitwise":torch.equal(a,b),"finite":bool(torch.isfinite(a).all()),
  "nrms":float((a-b).square().mean().sqrt()/b.square().mean().sqrt().clamp_min(1e-12)) if a.numel() else 0.,
  "max_abs":float((a-b).abs().max()) if a.numel() else 0.}
def fixture(lengths,slots):
 T=sum(lengths);H=32;D=128
 joined=(torch.randn(T,3*H*D)*.2).to(torch.bfloat16)
 q,k,v=[joined.narrow(1,i*H*D,H*D).view(T,H,D) for i in range(3)]
 g=(-torch.rand(T,H,D)*.04-.002).contiguous()
 beta=(torch.rand(T,H)*.5+.1).contiguous()
 state=(torch.randn(5,H,D,D)*.02).contiguous()
 boundaries=[0]
 for L in lengths:boundaries.append(boundaries[-1]+L)
 return [q,k,v,g,beta,state,torch.tensor(slots,dtype=torch.int32),torch.tensor(boundaries,dtype=torch.int32)]
cases=[([L],[1]) for L in (0,1,16,17,31,32,33,64,127,257,1024)]
cases += [([33,257],[1,3]),([0,65,33],[0,2,-1]),([17,0,255],[-1,1,4])]
torch.manual_seed(71);rows=[]
for lengths,slots in cases:
 vals=fixture(lengths,slots);initial=vals[5].clone()
 vals[5].copy_(initial);ref=call(torch,vals,"frozen")[0].clone();state_ref=vals[5].clone()
 for name in ("uniform1","balanced","queue32"):
  for W in ((1,8,16) if name=="queue32" and max(lengths)>32 else (8,)):
   vals[5].copy_(initial);out,state,metrics=call(torch,vals,name,W,True)
   errs=[error(out,ref),error(state,state_ref)]
   assert all(e["finite"] and e["nrms"]<1e-5 for e in errs),(n,lengths,name,W,errs)
   assert state.data_ptr()==vals[5].data_ptr() and metrics.shape==(n,12)
   active_chunks=sum((L+31)//32 for L,slot in zip(lengths,slots) if slot>=0)*32
   if active_chunks:assert all(x==1 for x in metrics[:,1].tolist())
   else:assert not metrics.any()
   if name=="queue32":
    assert int(metrics[:,2].sum())==active_chunks and int(metrics[:,3].sum())==active_chunks*4
   rows.append({"lengths":lengths,"slots":slots,"variant":name,"window":W,"errors":errs})
# Repeat on exact serving operands, with randomly interleaved policy/windows.
vals,raw,capture_sha=exact(torch);initial=vals[5].clone()
ref=call(torch,vals,"frozen")[0].clone();state_ref=vals[5].clone()
specs=[(name,W) for name in ("uniform1","balanced","queue32") for W in (4,8,16)]*2
random.Random(100+n).shuffle(specs)
for name,W in specs:
 vals[5].copy_(initial);out,state,metrics=call(torch,vals,name,W,True)
 errs=[error(out,ref),error(state,state_ref)]
 assert all(e["finite"] and e["nrms"]<1e-5 for e in errs),(n,name,W,errs)
 if name=="queue32":
  assert int(metrics[:,2].sum())==16384 and int(metrics[:,3].sum())==65536
 rows.append({"real_capture":True,"variant":name,"window":W,"errors":errs,"workers_with_consume":int((metrics[:,3]>0).sum())})
# Warm all RV and buffer capacities, then verify reused calls do not grow scratch.
for name in ("uniform1","balanced","queue32"):
 vals[5].copy_(initial);call(torch,vals,name,16)
before=int(torch.ops.kda_adaptive.growth())
for _ in range(3):
 for name in ("queue32","balanced","uniform1"):
  vals[5].copy_(initial);call(torch,vals,name,8)
assert int(torch.ops.kda_adaptive.growth())==before
# A duplicate live slot must be rejected before any computation.
bad=fixture([1,1],[1,1]);snapshot=bad[5].clone()
try:call(torch,bad,"queue32")
except RuntimeError:pass
else:raise AssertionError("Duplicate slot accepted")
assert torch.equal(bad[5],snapshot)
record={"complete":True,"cores":n,"records":rows,"workers":workers,"receipt":receipt,
 "source_sha256":sha(__file__),"capture_sha256":capture_sha,"zero_warm_scratch_growth":True,"duplicate_slot_rejected":True}
(DEST/f"validation_c{n}.json").write_text(json.dumps(record,indent=2)+"\n")
print("ADAPTIVE_NUMERIC",n,len(rows),max(e["nrms"] for r in rows for e in r["errors"]),flush=True)
