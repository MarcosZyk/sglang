"""Replay real selected-layer inputs without timing; verify the frozen route. Docker only."""
from pathlib import Path
import hashlib,json,os,sys
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"config.json").read_text())
sys.path.insert(0,str(ROOT/"research/kda_system"))
from balanced_affinity import cpus_for
cpus=cpus_for(CFG["cores"]);os.sched_setaffinity(0,cpus)
os.environ.update(OMP_NUM_THREADS=str(CFG["cores"]),MKL_NUM_THREADS=str(CFG["cores"]))
for key in ("OMP_PLACES","OMP_PROC_BIND","OMP_WAIT_POLICY"):os.environ.pop(key,None)
import torch,sgl_kernel
torch.set_grad_enabled(False);torch.set_num_threads(CFG["cores"]);torch.set_num_interop_threads(1)
binding=torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str,cpus)))
os.environ.setdefault("AMX_KDA_AB_CONTROL","/tmp/paper_validation_unused")
sys.path.insert(0,str(ROOT/"research/kda_system/gpu_graph_ab_v2_20261201"))
import runtime_ab
runtime_ab.load()
for rel in (".cache/torch_extensions/kda_head_reuse_20261202/kda_head_reuse_20261202.so",
            ".cache/torch_extensions/kda_state_io_cw_20261202/kda_state_io_cw_20261202.so",
            ".cache/torch_extensions/kda_three_step_20261202/kda_three_step_20261202.so",
            ".cache/torch_extensions/kda_paper_prefill_20261203/kda_paper_prefill_20261203.so"):
 torch.ops.load_library(str(ROOT/rel))
def error(a,b):
 a=a.double();b=b.double();delta=a-b
 return {"bitwise":bool(torch.equal(a,b)),"nrms":float(delta.square().mean().sqrt()/b.square().mean().sqrt().clamp_min(1e-12)),
         "max_abs":float(delta.abs().max()),"finite":bool(torch.isfinite(a).all())}
rows=[];capture_sha={}
for L in CFG["lengths"]:
 path=ROOT/"reports/kda_system/prefill_paper_20261203/captures"/f"L{L}.pt"
 capture_sha[str(L)]=hashlib.sha256(path.read_bytes()).hexdigest()
 data=torch.load(path,map_location="cpu",weights_only=False);original=data["args"]
 assert original[0].size(0)==L and original[-1] is False
 def call(graph,variant):
  values=list(original);values[10]=values[10].clone();values[11]=values[11].clone()
  graph.reserve_forward_workspace(values[0],L,values[11].size(1))
  output,times=graph.forward(*values,variant,False)
  assert times is None
  return output,values[10],values[11]
 values={}
 for name,variant in (("G",0),("S1",1),("S2",2),("S3",3)):
  got=call(torch.ops.kda_paper_prefill,variant);ref=call(torch.ops.kda_three_step,variant)
  errs=[error(a,b) for a,b in zip(got,ref)]
  assert all(x["bitwise"] and x["finite"] for x in errs),(L,name,errs)
  rows.append({"length":L,"variant":name,"reference":"frozen_three_step","errors":errs})
  values[name]=got
 for name in ("S2","S3"):
  errs=[error(a,b) for a,b in zip(values[name],values["S1"])]
  assert all(x["bitwise"] for x in errs),(L,name,errs)
  rows.append({"length":L,"variant":name,"reference":"S1","errors":errs})
 values["S64"]=call(torch.ops.kda_paper_prefill,4)
 for name in ("S1","S64"):
  indices=original[12].long()
  lhs=(values[name][0],values[name][1][indices],values[name][2][indices])
  rhs=(values["G"][0],values["G"][1][indices],values["G"][2][indices])
  errs=[error(a,b) for a,b in zip(lhs,rhs)]
  assert all(x["finite"] and x["nrms"]<.03 for x in errs),(L,name,errs)
  rows.append({"length":L,"variant":name,"reference":"G_cross_algorithm","errors":errs,"nrms_tolerance":.03})
 print("PAPER_CAPTURE_VALID",L,flush=True)
dest=ROOT/"reports/kda_system/prefill_paper_20261203"
result={"complete":True,"config_sha256":hashlib.sha256((HERE/"config.json").read_bytes()).hexdigest(),
        "records":rows,"count":len(rows),"capture_sha256":capture_sha,"binding":binding,
        "graph_receipt":json.loads((HERE/"generated/receipt.json").read_text()),
        "scope":"Same real layer1 operator input at each requested length; S64 cross-algorithm check is tolerance-based."}
(dest/"capture_validation.json").write_text(json.dumps(result,indent=2)+"\n")
print("PAPER_CAPTURE_VALIDATION_COMPLETE",len(rows),flush=True)
