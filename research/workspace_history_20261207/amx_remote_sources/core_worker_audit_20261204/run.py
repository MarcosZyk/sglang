"""Static process per budget and replicate, matching the published thread environment."""
from pathlib import Path
import json,os,random,subprocess,sys
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
DEST=ROOT/"reports/kda_system/core_worker_audit_20261204";DEST.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/"research/kda_system"))
from balanced_affinity import cpus_for
if not (DEST/"isa/summary.json").exists():subprocess.run([sys.executable,str(HERE/"isa_check.py")],check=True)
else:assert json.loads((DEST/"isa/summary.json").read_text())["complete"]
runs=[]
for rep in range(3):
 order=[32,48,64,80];random.Random(20261204+rep).shuffle(order)
 for n in order:
  target=DEST/f"c{n}_rep{rep}.json"
  if not target.exists():
   cpus=sorted(cpus_for(n))
   env={**os.environ,"OMP_NUM_THREADS":str(n),"MKL_NUM_THREADS":str(n),
    "OMP_PLACES":",".join("{"+str(c)+"}" for c in cpus),"OMP_PROC_BIND":"true","OMP_THREAD_LIMIT":str(n),
    "AMX_CORE_STATIC_CORES":str(n),"SGLANG_CPU_OMP_THREADS_BIND":",".join(map(str,cpus)),
    "OPENBLAS_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1","LD_PRELOAD":""}
   for k in ("OMP_WAIT_POLICY","GOMP_CPU_AFFINITY","DNNL_JIT_DUMP","ONEDNN_JIT_DUMP","DNNL_VERBOSE","ONEDNN_VERBOSE"):env.pop(k,None)
   with (DEST/f"c{n}_rep{rep}.log").open("w") as log:
    subprocess.run([sys.executable,str(HERE/"measure.py"),"--cores",str(n),"--rep",str(rep)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
  row=json.loads(target.read_text());assert row["complete"]
  runs.append(target.name)
  print("WORKER_RUN",n,rep,row["profiles"][0]["amx_calling_workers"],flush=True)
(DEST/"runs.json").write_text(json.dumps({"complete":True,"runs":runs},indent=2)+"\n")
print("WORKER_RUNS_COMPLETE",len(runs),flush=True)
