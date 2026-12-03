"""Derive the two-arm paper campaign from frozen decode code. Docker only."""
from pathlib import Path
import ast,hashlib,json,shutil
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace"); HERE=Path(__file__).resolve().parent
OLD=ROOT/"research/kda_system/decode_custom_20261202"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def replace(s,a,b):
 assert s.count(a)==1,(a[:100],s.count(a))
 return s.replace(a,b)
source=(OLD/"run_serving.py").read_text()
source=replace(source,'p.add_argument("--pilot",action="store_true");p.add_argument("--candidate",default="FuseRow1",choices=("FuseRow1","FuseAlg2"));args=p.parse_args()',
'''p.add_argument("--pilot",action="store_true");p.add_argument("--candidate",default="FuseRow1",choices=("FuseRow1",))
p.add_argument("--batches",nargs="+",type=int,default=[1,2,4,8,16])
p.add_argument("--output-tokens",type=int,default=64);args=p.parse_args()
assert all(B in (1,2,4,8,16) for B in args.batches) and len(set(args.batches))==len(args.batches)
assert args.output_tokens>=8 and args.rounds>=1''')
source=source.replace('reports/kda_system/decode_custom_20261202/serving','reports/kda_system/decode_paper_20261203/serving')
source=replace(source,'"model_revision":PLAN["model_revision"],"input_length":len(SOURCE),"output_tokens":32,',
'''"model_revision":PLAN["model_revision"],"input_length":len(SOURCE),"output_tokens":args.output_tokens,
 "batches":args.batches,"rounds":args.rounds,
 "started_unix":time.time(),"ipc_before":[p.name for p in Path("/dev/shm").glob("deepspeed_allreduce_buffer_*")],''')
source=replace(source,'"decode_kernel_metric":"N/A fused operator lacks recurrence-only wall boundary",',
'''"decode_kernel_metric":"complete fused decode operator including dispatch; recurrence-only remains N/A",
 "kernel_boundary":"decode_route.forward: conv+SiLU, gate/beta/QK normalization, state update/readout, gated RMSNorm; excludes input/output projections",
 "layer_boundary":"inclusive decoder layer1 including attention/projections, residual/norm and MoE",''')
source=replace(source,'def generate(name,B,arm,detail=False,tokens=32):','def generate(name,B,arm,detail=False,tokens=None):\n if tokens is None:tokens=args.output_tokens')
source=replace(source,' "decode_operator_ms":sum(x["operator_wall_ms"] for x in dec),"cohort_wall_ms":(finished-started)/1e6,',
''' "decode_operator_ms":sum(x["operator_wall_ms"] for x in dec),"cohort_wall_ms":(finished-started)/1e6,
 "decode_steps":len(dec),"workers":dec[0]["workers"],''')
begin=source.index(' names=("Legacy"')
end=source.index(' assert all(status["parity"].values())',begin)
source=source[:begin]+''' names=("Base","FuseRow1")
 for B in args.batches:
  for warm_round in range(2):
   for name in names:
    arm=f"warm_{B}_{name}_{warm_round}"
    status.setdefault("warmups",[]).append(generate(name,B,arm,tokens=8))
    write(STATUS,status);print("WARMUP",B,name,warm_round,flush=True)
 schedule=[(B,rep) for B in args.batches for rep in range(args.rounds)]
 random.Random(args.seed+20261203).shuffle(schedule);status["schedule"]=schedule;write(STATUS,status)
 for B,rep in schedule:
  arms=[]
  for role,name in (("a","Base"),("c","FuseRow1"),("b","Base")):
   arm=f"B{B}_r{rep}_{role}";row=generate(name,B,arm);status["rows"].append(row);arms.append(arm);write(STATUS,status)
   print("DECODE_PAPER",args.seed,B,rep,role,row["decode_operator_ms"],row["metrics"]["decode_layer_ms"],flush=True)
  status["pairs"].append({"B":B,"round":rep,"arms":arms});write(STATUS,status)
 status["parity"]={str(B):all(x["output_ids"]==next(y["output_ids"] for y in status["rows"] if y["B"]==B)
  for x in status["rows"] if x["B"]==B) for B in args.batches}
'''+source[end:]
(HERE/"run_serving.py").write_text(source)
runtime=(OLD/"runtime_study.py").read_text()
runtime=replace(runtime,'import contextvars','import ctypes\nimport contextvars')
runtime=replace(runtime,'_HOOKED = set()','''_HOOKED = set()
_WORKERS = None
def verify_workers():
    global _WORKERS
    requested=list(map(int,os.environ["SGLANG_CPU_OMP_THREADS_BIND"].split(",")))
    n=len(requested);lib=ctypes.CDLL(str(ROOT/".cache/affinity_probe/probe.so"))
    a=(ctypes.c_int*n)();b=(ctypes.c_int*n)();lib.probe(a,b,ctypes.c_int(n))
    assert sorted(a)==sorted(requested) and all(c==1 for c in b),(list(a),list(b),requested)
    _WORKERS={"worker_cpus":list(a),"worker_affinity_counts":list(b),"threads":torch.get_num_threads(),
        "OMP_WAIT_POLICY":os.environ.get("OMP_WAIT_POLICY","unset(runtime default)")}
    assert _WORKERS["threads"]==n==64''')
runtime=replace(runtime,'        control = _control()\n        record = {','        if _WORKERS is None:verify_workers()\n        control = _control()\n        record = {\n            "workers":_WORKERS,')
(HERE/"runtime_study.py").write_text(runtime)
(HERE/"decode_route.py").write_bytes((OLD/"decode_route.py").read_bytes())
plugin=(OLD/"plugin/sitecustomize.py").read_text().replace('decode_custom_20261202','decode_paper_20261203')
(HERE/"plugin").mkdir(exist_ok=True);(HERE/"plugin/sitecustomize.py").write_text(plugin)
snapshot=HERE/"frozen_runtime_inputs";snapshot.mkdir(exist_ok=True)
for p in (OLD/"run_serving.py",OLD/"runtime_study.py",OLD/"decode_route.py",OLD/"decode.cpp",OLD/"build.py"):
 dest=snapshot/"decode_custom_20261202"/p.name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes())
for rel in ("research/kda_system/balanced_affinity.py","research/kda_system/gpu_graph_ab_v2_20261201/runtime_ab.py",
 "research/kda_system/cooperative_head_20261130/e2e/runtime_coop.py","research/kda_system/cooperative_head_20261130/e2e/plugin/sitecustomize.py",
 "research/kda_system/allocator_reuse_20261129/pool_plugin/pool_runtime.py","research/kda_system/moe_workspace_20261129/runtime.py"):
 dest=snapshot/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/rel).read_bytes())
receipt=ROOT/".cache/torch_extensions/kda_decode_custom_20261202/receipt.json"
r=json.loads(receipt.read_text())
assert sha(OLD/"decode.cpp")==r["source_sha256"]
assert sha(ROOT/".cache/torch_extensions/kda_decode_custom_20261202/kda_decode_custom_20261202.so")==r["binary_sha256"]
(snapshot/"native_receipt.json").write_bytes(receipt.read_bytes())
manifest={str(p.relative_to(snapshot)):sha(p) for p in snapshot.rglob("*") if p.is_file() and p.name!="manifest.json"}
(snapshot/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
for p in HERE.rglob("*.py"):ast.parse(p.read_text(),filename=str(p))
print("DECODE_PAPER_READY",flush=True)
