"""Reproduce lost affinity after an OpenMP team shrinks and expands; validate CPU places."""
from pathlib import Path
import ctypes,json,os,subprocess,sys
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"research/kda_system"))
from balanced_affinity import cpus_for
if len(sys.argv)>1:
 n=int(sys.argv[1]);mode=sys.argv[2];requested=sorted(cpus_for(n));os.sched_setaffinity(0,requested)
 import torch
 torch.set_num_threads(n);torch.set_num_interop_threads(1)
 lib=ctypes.CDLL(str(ROOT/".cache/experiment_build/core_scaling_20261204/binding.so"))
 a=(ctypes.c_int*n)();counts=(ctypes.c_int*n)();errs=(ctypes.c_int*n)();req=(ctypes.c_int*n)(*requested)
 if mode=="manual":lib.bind_workers(req,a,counts,errs,ctypes.c_int(n))
 def inspect(size):
  lib.inspect_workers(a,counts,ctypes.c_int(size))
  return {"threads":size,"cpus":list(a)[:size],"counts":list(counts)[:size]}
 before=inspect(n);small=inspect(n-4);after=inspect(n)
 valid=lambda row:sorted(row["cpus"])==requested and all(x==1 for x in row["counts"])
 assert valid(before)
 if mode=="places":assert valid(after),after
 print(json.dumps({"cores":n,"mode":mode,"before":before,"small":small,"after":after,"recreated_binding_valid":valid(after)}))
else:
 rows=[]
 for n in (32,48,64,80):
  for mode in ("manual","places"):
   env={**os.environ,"OMP_NUM_THREADS":str(n),"MKL_NUM_THREADS":str(n)}
   for k in ("OMP_PLACES","OMP_PROC_BIND","OMP_WAIT_POLICY","OMP_THREAD_LIMIT","GOMP_CPU_AFFINITY"):env.pop(k,None)
   if mode=="places":
    env.update(OMP_PLACES=",".join("{"+str(c)+"}" for c in sorted(cpus_for(n))),OMP_PROC_BIND="true",OMP_THREAD_LIMIT=str(n))
   result=subprocess.run([sys.executable,str(HERE/"test_pool_recreation.py"),str(n),mode],env=env,text=True,capture_output=True,check=True)
   row=json.loads(result.stdout.strip().splitlines()[-1]);rows.append(row)
   print("POOL_RECREATION",n,mode,row["recreated_binding_valid"],flush=True)
 assert all(x["recreated_binding_valid"] for x in rows if x["mode"]=="places")
 assert any(not x["recreated_binding_valid"] for x in rows if x["mode"]=="manual")
 d=ROOT/"reports/kda_system/core_scaling_20261204"
 (d/"pool_recreation_validation.json").write_text(json.dumps({"complete":True,"records":rows},indent=2)+"\n")
