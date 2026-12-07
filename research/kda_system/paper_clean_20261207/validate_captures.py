"""Replay real operator captures against frozen binaries; Docker only."""
from pathlib import Path
import argparse,hashlib,json,os,sys
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("captures");p.add_argument("--output",required=True);p.add_argument("--cores",type=int,default=64)
p.add_argument("--audit-buffer-reuse",action="store_true");p.add_argument("--buffers-only",action="store_true")
args=p.parse_args();assert not args.buffers_only or args.audit_buffer_reuse
assert not Path(args.output).exists()
validation_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent;P=args.cores
domains=[range(8,40),range(48,80),range(88,120)];cpus=[domains[i%3][i//3] for i in range(P)]
os.sched_setaffinity(0,cpus)
os.environ.update(OMP_NUM_THREADS=str(P),OMP_THREAD_LIMIT=str(P),OMP_PROC_BIND="true",
 OMP_PLACES=",".join("{"+str(x)+"}" for x in cpus),OMP_WAIT_POLICY="ACTIVE",MKL_NUM_THREADS=str(P))
import ctypes
_numa=ctypes.CDLL("libnuma.so.1")
import torch,sgl_kernel
torch.set_grad_enabled(False);torch.set_num_threads(P);torch.set_num_interop_threads(1)
os.sched_setaffinity(0,cpus)
binding=torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str,cpus)))
helper=ctypes.CDLL(str(ROOT/".cache/torch_extensions/kda_paper_clean_20261207/affinity.so"))
assert helper.bind_ordered((ctypes.c_int*P)(*cpus),P)==0
os.environ["AMX_KDA_AB_CONTROL"]="/tmp/clean_validation_unused"
sys.path.insert(0,str(ROOT/"research/kda_system/gpu_graph_ab_v2_20261201"))
import runtime_ab;runtime_ab.load()
sys.path.insert(0,str(ROOT/"research/kda_system/decode_paper_20261203/frozen_runtime_inputs/decode_custom_20261202"))
import decode_route
for rel in ("kda_head_reuse_20261202/kda_head_reuse_20261202.so",
 "kda_state_io_cw_20261202/kda_state_io_cw_20261202.so","kda_budget_team_20261204/kda_budget_team_20261204.so",
 "kda_paper_prefill_20261203/kda_paper_prefill_20261203.so","kda_paper_clean_20261207/kda_paper_gpu_v7_audit.so",
 "kda_paper_clean_20261207/kda_paper_clean_20261207.so"):
 torch.ops.load_library(str(ROOT/".cache/torch_extensions"/rel))
def error(a,b):
 bitwise=bool(torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)))
 af=a.double();bf=b.double()
 return {"bitwise":bitwise,"nrms":float((af-bf).square().mean().sqrt()/bf.square().mean().sqrt().clamp_min(1e-12)),
 "max_abs":float((af-bf).abs().max()),"finite":bool(torch.isfinite(af).all())}
rows=[]
cap=Path(args.captures)
paths=[cap] if cap.is_file() else sorted(cap.rglob("*.pt"))
def outputs(out,vals):
 idx=vals[12].long();active=idx[idx>=0]
 return (out.clone(),vals[10][active].clone(),vals[11][active].clone())
def call(variant,namespace):
 vals=list(original);vals[10]=vals[10].clone();vals[11]=vals[11].clone();vals[-2]=variant;vals[-1]=False
 namespace.reserve_forward_workspace(vals[0],vals[0].size(0),vals[11].size(1))
 out,times=namespace.forward(*vals);assert times is None
 if namespace is torch.ops.kda_paper_clean:
  clocks=namespace.clocks();assert all(x>=0 for x in clocks) and clocks[3]>0,clocks
 return outputs(out,vals)
for path in ([] if args.buffers_only else paths):
 original=torch.load(path,map_location="cpu",weights_only=False)["args"]
 if len(original)==18:original=list(original)+[0,False]
 decode=original[17]
 if not decode:
  candidates={}
  for name,n in (("G",0),("S1",1),("S2",2),("S3",3),("S64",4),("Shared",5),("Uniform1",6)):
   got=call(n,torch.ops.kda_paper_clean);candidates[name]=got
   if n<=4:
    ref=call(n,torch.ops.kda_paper_prefill)
    errs=[error(a,b) for a,b in zip(got,ref)]
    assert all(x["bitwise"] and x["finite"] for x in errs),(path,name,errs)
    rows.append({"capture":str(path),"variant":name,"reference":"frozen_paper","errors":errs})
  for name in ("S2","S3","Shared","Uniform1"):
   errs=[error(a,b) for a,b in zip(candidates[name],candidates["S1"])]
   assert all(x["bitwise"] for x in errs),(path,name,errs)
   rows.append({"capture":str(path),"variant":name,"reference":"S1_same_algorithm","errors":errs})
  for name in ("S1","S64"):
   errs=[error(a,b) for a,b in zip(candidates[name],candidates["G"])]
   main_prefill=original[13].numel()==2 and original[0].size(0)>=1024
   assert all(x["finite"] for x in errs),(path,name,errs)
   if main_prefill:assert all(x["nrms"]<.02 for x in errs),(path,name,errs)
   rows.append({"capture":str(path),"variant":name,"reference":"G_cross_algorithm","errors":errs,
    "nrms_limit":.02 if main_prefill else None,"scope":"formal main prefill" if main_prefill else "diagnostic only; short fixed decode-prefill is not a G comparison"})
 else:
  values={}
  for name in ("Base","FuseRow1"):
   vals=list(original);vals[10]=vals[10].clone();vals[11]=vals[11].clone()
   for step in range(64):out,times=decode_route.forward(vals,name,False)
   values[name]=outputs(out,vals)
  errs=[error(a,b) for a,b in zip(values["FuseRow1"],values["Base"])]
  assert errs[1]["bitwise"] and all(x["finite"] and x["nrms"]<.02 for x in errs),(path,errs)
  rows.append({"capture":str(path),"variant":"FuseRow1","reference":"Base","steps":64,"errors":errs,"nrms_limit":.02})
 print("CLEAN_NUMERIC_CAPTURE",path,flush=True)
buffer_reuse=[]
if args.audit_buffer_reuse:
 def counters():
  return {"capacity_growth":int(torch.ops.kda_paper_gpu_v7.growth()),
          "initialized_bytes":int(torch.ops.kda_paper_gpu_v7.initialized_bytes())}
 prefill_paths=[]
 for path in paths:
  vals=torch.load(path,map_location="cpu",weights_only=False)["args"]
  if not vals[17]:prefill_paths.append((int(vals[0].size(0)),path))
 assert prefill_paths and min(t for t,_ in prefill_paths)==1024 and max(t for t,_ in prefill_paths)==32768
 biggest=max(prefill_paths,key=lambda x:x[0])[1];smallest=min(prefill_paths,key=lambda x:x[0])[1]
 # Warm the maximum graph shape, then verify real captured mixed-length calls.
 original=torch.load(biggest,map_location="cpu",weights_only=False)["args"]
 if len(original)==18:original=list(original)+[0,False]
 call(0,torch.ops.kda_paper_clean)
 for path in (smallest,biggest,smallest,biggest):
  original=torch.load(path,map_location="cpu",weights_only=False)["args"]
  if len(original)==18:original=list(original)+[0,False]
  before=counters();got=call(0,torch.ops.kda_paper_clean);after=counters()
  delta={k:after[k]-v for k,v in before.items()};assert all(v==0 for v in delta.values()),(path,delta)
  ref=call(0,torch.ops.kda_paper_prefill);errs=[error(a,b) for a,b in zip(got,ref)]
  assert all(e["bitwise"] and e["finite"] for e in errs),(path,errs)
  buffer_reuse.append({"mode":"captured_graph_borrowed_prefix","T":int(original[0].size(0)),
    "delta":delta,"errors":errs})
 # Cover owned-prefix and small-grid/large-grid switches with deterministic
 # valid operands. These are API edge cases, separate from formal main input.
 original=torch.load(smallest,map_location="cpu",weights_only=False)["args"]
 mixed=original[0];H=32;D=128
 q,k,v=[mixed[:,i*H*D:(i+1)*H*D].reshape(1024,H,D) for i in range(3)]
 gate=torch.full((1024,H,D),-.01,dtype=torch.float32);beta=torch.full((1024,H),.2,dtype=torch.float32)
 initial=torch.zeros((1,H,D,D),dtype=torch.float32);idx=torch.zeros(1,dtype=torch.int32)
 ns=torch.ops.kda_paper_gpu_v7
 def owned(T,C,reuse):
  state=initial.clone();cu=torch.tensor([0,T],dtype=torch.int32)
  out,_,times=ns.forward(q[:T],k[:T],v[:T],gate[:T].contiguous(),beta[:T].contiguous(),
                        state,idx,cu,C,reuse,False,True)
  assert times is None
  return out,state
 owned(1024,64,True)
 for T,C in ((64,64),(1024,32),(64,16),(1024,64)):
  before=counters();got=owned(T,C,True);after=counters()
  delta={k:after[k]-n for k,n in before.items()};assert all(n==0 for n in delta.values()),(T,C,delta)
  ref=owned(T,C,False);errs=[error(a,b) for a,b in zip(got,ref)]
  assert all(e["bitwise"] and e["finite"] for e in errs),(T,C,errs)
  buffer_reuse.append({"mode":"owned_prefix_API_edge","T":T,"C":C,
                       "small_grid":((T+C-1)//C)*H<=256,"delta":delta,"errors":errs})
 print("GROW_ONLY_BUFFER_AUDIT_PASS",len(buffer_reuse),flush=True)
result={"complete":True,"validation_only":args.buffers_only,"records":rows,"binding":str(binding),"cores":P,
 "validation_source_sha256":validation_source_sha256,
 "native_receipt":json.loads((HERE/"build_receipt.json").read_text()),
 "buffer_reuse":buffer_reuse,
 "capture_sha256":{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
Path(args.output).write_text(json.dumps(result,indent=2)+"\n")
print("CLEAN_NUMERICS_COMPLETE",len(rows),flush=True)
