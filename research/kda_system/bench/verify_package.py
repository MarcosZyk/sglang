from pathlib import Path
import torch
VARIANTS={"G":0,"S1":1,"S2":2,"S3":3,"S64":4,"Shared":5}
def fresh(values):
    values=list(values)
    for i in (10,11):values[i]=values[i].clone()
    return values
def result(output,args):
    return {"output":output.clone(),"conv_state":args[10].clone(),"state":args[11].clone()}

import argparse,ast,hashlib,json,os,runpy,subprocess,sys
assert Path("/.dockerenv").exists()
R=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(R))
parser=argparse.ArgumentParser()
parser.add_argument("--reference",required=True)
args=parser.parse_args()
for p in [*R.glob("runtime/**/*.py"),*R.glob("native/*.py"),*R.glob("bench/*.py")]:
 ast.parse(p.read_text(),filename=str(p))
subprocess.run(["bash","-n",str(R/"bench/run_isolated.sh")],check=True)
from runtime.paths import BUILD
for name in ("kda_head_reuse_20261202","kda_state_io_cw_20261202","kda_budget_team_20261204",
             "kda_short_conv_20261127","kda_short_conv_fused_v2_20261128","kda_cache_vecnorm",
             "kda_paper_gpu_v7_audit","kda_paper_balanced_20261207"):
 torch.ops.load_library(str(BUILD/name/(name+".so")))
from runtime import decode
torch.set_num_threads(64)
a=torch.load(R/"inputs/fixtures/prefill.pt",weights_only=False)["args"]
d=torch.load(R/"inputs/fixtures/decode.pt",weights_only=False)["args"]
gold=torch.load(args.reference,weights_only=False)
graph=torch.ops.kda_paper_balanced_20261207
graph.reserve_forward_workspace(torch.empty(1,dtype=torch.uint8),a[0].shape[0],32)
def counts():
 return {"graph":graph.growth(),"private":torch.ops.kda_head_reuse.scratch_growth_count(),
         "shared":torch.ops.kda_budget_team.growth(),"c64":torch.ops.kda_cw64.growth(),
         "gpu":torch.ops.kda_paper_gpu_v7.growth(),**decode.COUNTERS}
checks=[]
for name in list(VARIANTS)+list(decode.CONFIGS):
 def call():
  v=fresh(a if name in VARIANTS else d)
  if name in VARIANTS:
   v[-2]=VARIANTS[name];v[-1]=False;out,_=graph.forward(*v)
  else:out,_=decode.forward(v,name,False)
  return result(out,v)
 call()
 before=counts();observed=call();after=counts()
 assert before==after,(name,"steady workspace changed",before,after)
 assert all(torch.equal(observed[k],gold[name][k]) for k in observed),("PARITY",name)
 checks.append({"variant":name,"output_state_conv_bitwise":True,"steady_growth_zero":True})
# Install direct serving hooks without constructing or loading a model.
control=R/"build/verification_control.json";control.write_text('{"variant":"S3"}')
os.environ.update(AMX_KDA_ENABLED="1",AMX_HEAD_ABLATION_CONTROL=str(control),
 AMX_HEAD_ABLATION_TRACE=str(R/"build/layer.jsonl"),AMX_PAPER_MODEL_TRACE=str(R/"build/model.jsonl"),
 AMX_COOP_MAX_PREFILL_TOKENS="8192",AMX_MOE_WORKSPACE_MAX_TOKENS="8192",
 SGLANG_CPU_OMP_THREADS_BIND=",".join(str([list(range(8,40)),list(range(48,80)),list(range(88,120))][i%3][i//3]) for i in range(64)))
runpy.run_path(str(R/"runtime/plugin/sitecustomize.py"))
try:
 torch._C._dispatch_find_schema_or_throw("kda_graph_ab_v2::forward","")
except RuntimeError:pass
else:raise AssertionError("Legacy graph was loaded")
assert set(decode.CONFIGS)=={"Base","FuseRow1"}
receipt={"complete":True,"kind":"cleanup functional verification","model_loads":0,
 "performance_samples":0,"checks":checks,"direct_serving_hooks_import":True,
 "legacy_graph_loaded":False,"prefill_tokens":int(a[0].shape[0]),"decode_batch":int(d[0].shape[0]),
 "source_sha256":{str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest()
  for base in ("native","runtime","bench") for p in (R/base).rglob("*") if p.is_file() and p.suffix in (".py",".cpp",".inc",".sh")}}
(R/"results/cleanup_verification.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("CURRENT_PACKAGE_VERIFIED",len(checks),"paths; no model loads or benchmarks",flush=True)
