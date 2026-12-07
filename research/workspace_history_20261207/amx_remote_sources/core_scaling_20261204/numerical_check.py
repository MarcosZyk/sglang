"""Replay matched captured prefill input and a 64-step decode chain across all budgets."""
from pathlib import Path
import ast,hashlib,json,os,sys
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent;DEST=ROOT/"reports/kda_system/core_scaling_20261204"
CFG=json.loads((HERE/"config.json").read_text())
sys.path.insert(0,str(ROOT/"research/kda_system"))
from balanced_affinity import configure
configure(80)
import torch
torch.set_num_threads(80);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
import core_binding
os.environ.setdefault("AMX_KDA_AB_CONTROL","/tmp/core_validation_unused")
sys.path.insert(0,str(ROOT/"research/kda_system/gpu_graph_ab_v2_20261201"))
import runtime_ab
runtime_ab.load()
for rel in ("kda_head_reuse_20261202/kda_head_reuse_20261202.so","kda_state_io_cw_20261202/kda_state_io_cw_20261202.so",
 "kda_paper_prefill_20261203/kda_paper_prefill_20261203.so","kda_decode_custom_20261202/kda_decode_custom_20261202.so"):
 torch.ops.load_library(str(ROOT/".cache/torch_extensions"/rel))
def error(a,b):
 a=a.double();b=b.double();d=a-b
 return {"bitwise":torch.equal(a,b),"nrms":float(d.square().mean().sqrt()/b.square().mean().sqrt().clamp_min(1e-12)),
  "max_abs":float(d.abs().max()),"finite":bool(torch.isfinite(a).all())}
rows=[];capture_sha=None
if "prefill" in CFG["phases"]:
 path=DEST/"captures"/f'L{CFG["prefill_length"]}.pt';capture_sha=hashlib.sha256(path.read_bytes()).hexdigest()
 data=torch.load(path,map_location="cpu",weights_only=False);args=data["args"]
 refs={}
 for n in CFG["cores"]:
  core_binding.set_cores(n);got={}
  for name,variant in (("G",0),("S3",3)):
   values=list(args);values[10]=values[10].clone();values[11]=values[11].clone()
   torch.ops.kda_paper_prefill.reserve_forward_workspace(values[0],values[0].size(0),values[11].size(1))
   out,times=torch.ops.kda_paper_prefill.forward(*values,variant,False);assert times is None
   got[name]=tuple(x.clone() for x in (out,values[10],values[11]))
   if name not in refs:refs[name]=got[name]
   errs=[error(a,b) for a,b in zip(got[name],refs[name])]
   assert all(x["finite"] and x["bitwise"] for x in errs),(n,name,errs)
   rows.append({"workload":"prefill","cores":n,"variant":name,"reference":"same_variant_32cores","errors":errs})
  idx=args[12].long()
  errs=[error(a,b) for a,b in zip((got["S3"][0],got["S3"][1][idx],got["S3"][2][idx]),
                               (got["G"][0],got["G"][1][idx],got["G"][2][idx]))]
  assert all(x["finite"] and x["nrms"]<.03 for x in errs),(n,errs)
  rows.append({"workload":"prefill","cores":n,"variant":"S3","reference":"G_cross_algorithm","errors":errs,"nrms_tolerance":.03})
  print("CORE_PREFILL_VALID",n,flush=True)
if "decode" in CFG["phases"]:
 source=(ROOT/"research/kda_system/decode_custom_20261202/common.py").read_text();tree=ast.parse(source)
 namespace={"torch":torch,"op":torch.ops.kda_decode_custom,"CONFIGS":{"Base":(0,0,1,True),"FuseRow1":(2,0,1,True)}}
 for node in tree.body:
  if isinstance(node,ast.FunctionDef) and node.name in ("fixture","run","reset","error"):
   exec(ast.get_source_segment(source,node),namespace)
 refs={}
 for safe in (False,True):
  for dtype in (torch.float32,torch.bfloat16):
   f=namespace["fixture"](1,31,csdtype=dtype,optional=not safe);f["lower"]=-5. if safe else float("nan")
   for n in CFG["cores"]:
    core_binding.set_cores(n);got={}
    for name in ("Base","FuseRow1"):
     namespace["reset"](f)
     for step in range(64):namespace["run"](f,name)
     got[name]=tuple(x.clone() for x in (f["out"],f["state"],f["cs"]))
     key=(safe,str(dtype),name)
     if key not in refs:refs[key]=got[name]
     errs=[error(a,b) for a,b in zip(got[name],refs[key])]
     assert all(x["finite"] and x["bitwise"] for x in errs),(n,name,errs)
    errs=[error(a,b) for a,b in zip(got["FuseRow1"],got["Base"])]
    assert errs[0]["nrms"]<.002 and errs[1]["nrms"]<2e-6 and errs[2]["bitwise"]
    rows.append({"workload":"decode","cores":n,"safe":safe,"conv_dtype":str(dtype),"steps":64,"errors":errs,"cross_core_bitwise":True})
 print("CORE_DECODE_VALID",flush=True)
(DEST/"numerical_validation.json").write_text(json.dumps({"complete":True,"count":len(rows),"records":rows,"capture_sha256":capture_sha},indent=2)+"\n")
print("CORE_NUMERICAL_COMPLETE",len(rows),flush=True)
