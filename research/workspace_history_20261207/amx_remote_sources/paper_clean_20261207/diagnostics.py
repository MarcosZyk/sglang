"""Cold complete-operator and resident L1-tile diagnostics; Docker only."""
from pathlib import Path
import argparse,ctypes,hashlib,json,os,random,statistics,sys,time
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("--kind",choices=("cold","l1"),required=True)
p.add_argument("--wait",choices=("ACTIVE","PASSIVE"),default="ACTIVE");p.add_argument("--load",type=int,required=True)
p.add_argument("--captures");p.add_argument("--output",required=True);p.add_argument("--validate-only",action="store_true");a=p.parse_args()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
domains=[range(8,40),range(48,80),range(88,120)];cpus=[domains[i%3][i//3] for i in range(64)]
os.sched_setaffinity(0,cpus)
os.environ.update(OMP_NUM_THREADS="64",OMP_THREAD_LIMIT="64",OMP_PROC_BIND="true",
 OMP_PLACES=",".join("{"+str(x)+"}" for x in cpus),OMP_WAIT_POLICY=a.wait,MKL_NUM_THREADS="64")
ctypes.CDLL("libnuma.so.1")
import torch,sgl_kernel
torch.set_grad_enabled(False);torch.set_num_threads(64);torch.set_num_interop_threads(1)
os.sched_setaffinity(0,cpus);torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str,cpus)))
helper=ctypes.CDLL(str(ROOT/".cache/torch_extensions/kda_paper_clean_20261207/affinity.so"))
assert helper.bind_ordered((ctypes.c_int*64)(*cpus),64)==0
probe=ctypes.CDLL(str(ROOT/".cache/affinity_probe/probe.so"));got=(ctypes.c_int*64)();cnt=(ctypes.c_int*64)()
probe.probe(got,cnt,64);assert list(got)==cpus and all(x==1 for x in cnt)
rng=random.Random(61207+a.load);records=[];numerics=[]
result={"complete":False,"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"native_receipt":json.loads((HERE/"build_receipt.json").read_text()),"validation_only":a.validate_only,"kind":a.kind,"load":a.load,"wait_policy":a.wait,"worker_cpus":list(got),"rows":records,"numerics":numerics}
out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);assert not out.exists()
def save():out.write_text(json.dumps(result,indent=2)+"\n")
def error(x,y):
 xf=x.double();yf=y.double()
 return {"bitwise":bool(torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))),
 "nrms":float((xf-yf).square().mean().sqrt()/yf.square().mean().sqrt().clamp_min(1e-12))}
def paired(case,contrast,one):
 if a.validate_only:return
 for rep in range(5):
  armvals=[];raw=[]
  for name in (contrast[0],contrast[1],contrast[0]):
   samples=[one(name) for _ in range(3)];raw.append(samples);armvals.append(statistics.median(samples))
  x,c,y=armvals
  records.append({"case":case,"contrast":contrast,"round":rep,"raw_ms":raw,
   "A1_ms":x,"C_ms":c,"A2_ms":y,"ratio":.5*(x+y)/c,"aa_pct":100*abs(x-y)/(.5*(x+y))})
  save()
if a.kind=="cold":
 assert a.captures
 sys.path.insert(0,str(ROOT/"research/kda_system/decode_paper_20261203/frozen_runtime_inputs/decode_custom_20261202"))
 import decode_route
 op=decode_route.OP;flush=torch.zeros(0 if a.validate_only else 1152*1024*1024,dtype=torch.uint8)
 result.update(flush_bytes=flush.numel(),L3_bytes=504<<20,scope="Cold complete decode adapter; source captured from real serving. Inputs compacted once outside timing.")
 captures={}
 for path in sorted(Path(a.captures).rglob("decode.pt")):
  data=torch.load(path,weights_only=False);vals=data["args"];captures.setdefault(vals[0].size(0),(path,vals))
 assert set(captures)=={1,2,4,8,16},set(captures)
 result["capture_sha256"]={str(B):hashlib.sha256(p.read_bytes()).hexdigest() for B,(p,v) in captures.items()}
 for B in (1,2,4,8,16):
  path,values=captures[B];values=list(values);idx=values[12].long()
  values[10]=values[10].transpose(1,2)[idx].clone().transpose(1,2)
  values[11]=values[11][idx].contiguous();values[12]=torch.arange(B,dtype=torch.int32)
  for i in (0,1,2,3):values[i]=values[i].contiguous()
  initial_cs=values[10].clone();initial_state=values[11].clone()
  names=("Base","FuseRow1","FuseAlg2","Team64") if B==1 else ("Base","FuseRow1")
  for name in names:decode_route.forward(values,name,False)
  cache=next(v for v in decode_route.CACHE.values() if v["sources"][0] is values[4])
  cold=[values[11],values[10].transpose(1,2),*values[:4],*cache["packed"]]
  def one(name):
   values[10].copy_(initial_cs);values[11].copy_(initial_state);op.cold(flush,cold)
   started=time.perf_counter_ns();decode_route.forward(values,name,False)
   return (time.perf_counter_ns()-started)/1e6
  paired(f"B{B}",("Base","FuseRow1"),one)
  if B==1:paired("B1",("FuseAlg2","Team64"),one)
  snaps={}
  for name in names:
   values[10].copy_(initial_cs);values[11].copy_(initial_state)
   output,_=decode_route.forward(values,name,False)
   snaps[name]=(output.clone(),values[10].clone(),values[11].clone())
  for name in names[1:]:
   errs=[error(x,y) for x,y in zip(snaps[name],snaps["Base"])]
   assert errs[1]["bitwise"] and all(x["nrms"]<.02 for x in errs),(name,errs)
   numerics.append({"B":B,"variant":name,"reference":"Base","errors":errs})
  if B==1:
   errs=[error(x,y) for x,y in zip(snaps["Team64"],snaps["FuseAlg2"])]
   assert all(x["bitwise"] for x in errs),errs
   numerics.append({"B":B,"variant":"Team64","reference":"FuseAlg2_same_algorithm","errors":errs})
  save()
else:
 torch.ops.load_library(str(ROOT/".cache/torch_extensions/kda_decode_l1_diag_20261207/kda_decode_l1_diag.so"))
 op=torch.ops.kda_decode_l1_diag
 result["l1_binary_sha256"]=hashlib.sha256((ROOT/".cache/torch_extensions/kda_decode_l1_diag_20261207/kda_decode_l1_diag.so").read_bytes()).hexdigest()
 gen=torch.Generator().manual_seed(31)
 state=torch.randn(32,128,generator=gen)*.01
 q=torch.randn(128,generator=gen);q=q/q.norm()/128**.5
 k=torch.randn(128,generator=gen);k=k/k.norm()
 v=torch.randn(128,generator=gen)*.1
 alpha=torch.exp(-torch.rand(128,generator=gen)*.1)
 operands=torch.stack((q,k,v,alpha))
 modes={"Base":0,"Row1":1,"Alg1":2,"Row2":3}
 result.update(scope="Single CPU L1 resident 32x128 FP32 state tile, frozen native recurrence routines. Base scratch+state+operands below 48KiB L1D.",
 state_bytes=state.numel()*4,base_scratch_bytes=32*128*4,operand_bytes=operands.numel()*4,
 loops=50000,measurement_cpu=cpus[0],fixture_seed=31)
 snaps={name:op.l1(state,operands,.4,mode,64)[1:] for name,mode in modes.items()}
 for name in ("Row1","Alg1","Row2"):
  errs=[error(x,y) for x,y in zip(snaps[name],snaps["Base"])]
  assert errs[0]["bitwise"] and errs[1]["nrms"]<.02,(name,errs)
  numerics.append({"variant":name,"errors":errs})
 def one(name):return op.l1(state,operands,.4,modes[name],50000)[0]
 for contrast in (("Base","Row1"),("Row1","Alg1"),("Row1","Row2")):paired("L1_tile32",contrast,one)
result["complete"]=True;save();print("DIAGNOSTIC_COMPLETE",a.kind,a.wait,a.load,len(records),flush=True)
