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

torch.ops.load_library(str(ROOT/".cache/torch_extensions/kda_paper_t8_20261207/kda_paper_t8_20261207.so"))
old=torch.ops.kda_paper_clean;new=torch.ops.kda_paper_t8_20261207
def bitwise(x,y):return bool(torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8)))
def call(ns,original,n):
 vals=list(original);vals[10]=vals[10].clone();vals[11]=vals[11].clone();vals[-2]=n;vals[-1]=False
 ns.reserve_forward_workspace(vals[0],vals[0].size(0),vals[11].size(1))
 out,times=ns.forward(*vals);assert times is None
 active=vals[12].long();active=active[active>=0]
 return out.clone(),vals[10][active].clone(),vals[11][active].clone()
rows=[];paths=sorted(Path(args.captures).rglob("*.pt"))
for path in paths:
 vals=torch.load(path,map_location="cpu",weights_only=False)["args"];assert not vals[17]
 ref=call(old,vals,3)
 for n,name in ((3,"S3"),(7,"T8")):
  got=call(new,vals,n);errs=[{"bitwise":bitwise(x,y),"finite":bool(torch.isfinite(x).all())} for x,y in zip(got,ref)]
  assert all(e["bitwise"] and e["finite"] for e in errs),(path,name,errs)
  rows.append({"capture":str(path),"variant":name,"reference":"frozen_current_S3","errors":errs})
 print("T8_NUMERIC_CAPTURE",path,flush=True)
assert rows
result={"complete":True,"records":rows,"cores":P,"validation_source_sha256":validation_source_sha256,
 "native_receipt":json.loads((HERE/"t8_build_receipt.json").read_text()),
 "capture_sha256":{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}}
Path(args.output).write_text(json.dumps(result,indent=2)+"\n")
print("PRIORITY_T8_NUMERICS_COMPLETE",len(rows),flush=True)
