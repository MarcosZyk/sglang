"""Bitwise capped/default decode on captured inputs, 64 recurrent replays."""
from pathlib import Path
import argparse,ctypes,hashlib,json,os,sys
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("captures");p.add_argument("--output",required=True);p.add_argument("--cores",type=int,required=True);a=p.parse_args()
assert not Path(a.output).exists()
HERE=Path(__file__).resolve().parent;ROOT=Path("/workspace");P=a.cores
domains=[range(8,40),range(48,80),range(88,120)];cpus=[domains[i%3][i//3] for i in range(P)]
os.sched_setaffinity(0,cpus);os.environ.update(OMP_NUM_THREADS=str(P),OMP_THREAD_LIMIT=str(P),OMP_PROC_BIND="true",
 OMP_PLACES=",".join("{"+str(c)+"}" for c in cpus),OMP_WAIT_POLICY="ACTIVE",MKL_NUM_THREADS=str(P))
numa=ctypes.CDLL("libnuma.so.1")
import torch,sgl_kernel
torch.set_grad_enabled(False);torch.set_num_threads(P);torch.set_num_interop_threads(1)
os.sched_setaffinity(0,cpus);torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str,cpus)))
helper=ctypes.CDLL(str(ROOT/".cache/torch_extensions/kda_paper_clean_20261207/affinity.so"))
assert helper.bind_ordered((ctypes.c_int*P)(*cpus),P)==0
sys.path.insert(0,str(HERE.parent/"decode_paper_20261203/frozen_runtime_inputs/decode_custom_20261202"))
import decode_route
torch.ops.load_library(str(ROOT/".cache/torch_extensions/kda_decode_capped_20261207/kda_decode_capped_20261207.so"))
new=torch.ops.kda_decode_capped_20261207
def bitwise(x,y):return bool(torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8)))
rows=[];paths=[]
for path in sorted(Path(a.captures).rglob("*.pt")):
 original=torch.load(path,map_location="cpu",weights_only=False)["args"]
 if not original[17]:continue
 paths.append(path);B=original[0].size(0);assert B in (1,4)
 vals=[]
 for _ in range(2):
  v=list(original);v[10]=v[10].clone();v[11]=v[11].clone();vals.append(v)
 # Populate the common cache once; restore states before the paired replays.
 decode_route.forward(vals[0],"FuseRow1",False)
 for v in vals:v[10].copy_(original[10]);v[11].copy_(original[11])
 key=tuple(decode_route.identity(original[i]) for i in (4,5,6,7,8,9))
 item=decode_route.CACHE[key];qkv,core,out,indices=item["buffers"][(B,32)]
 counters=dict(decode_route.COUNTERS);step_rows=[]
 for step in range(64):
  default,_=decode_route.forward(vals[0],"FuseRow1",False);reference=default.clone()
  x,g,b,ng,cw,cb,al,dt,nw,nb,cs,state,idx,cu,prefix,lower,eps,*_=vals[1]
  indices.copy_(idx)
  capped,times=new.forward(x,g,b,ng,item["packed"],cs,state,indices,qkv,core,out,lower,eps,2,0,1,True,False)
  checks={"output_bitwise":bitwise(capped,reference),"conv_state_bitwise":bitwise(vals[0][10],cs),
   "recurrent_state_bitwise":bitwise(vals[0][11],state),"finite":bool(torch.isfinite(capped).all()) and bool(torch.isfinite(state).all())}
  assert times is None and all(checks.values()),(path,step,checks)
  assert decode_route.COUNTERS==counters
  step_rows.append({"step":step,**checks})
 rows.append({"capture":str(path),"batch":B,"allocated_threads":P,"effective_threads":min(P,B*32),
  "steps":64,"same_packed_cache_and_output_buffers":True,"workspace_counter_delta":{k:0 for k in counters},"step_checks":step_rows})
 print("CAPPED_NUMERIC_CAPTURE",B,path,flush=True)
assert rows and {r["batch"] for r in rows}=={1,4}
result={"complete":True,"records":rows,"cores":P,"native_receipt":json.loads((HERE/"capped_build_receipt.json").read_text()),
 "validation_source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 "capture_sha256":{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
 "scope":"64 recurrent replays per real Layer1 projected-input capture, not 64 distinct projected inputs. Serving token checks cover actual generated tokens separately."}
Path(a.output).write_text(json.dumps(result,indent=2)+"\n")
print("PRIORITY_CAPPED_NUMERICS_COMPLETE",len(rows),flush=True)
