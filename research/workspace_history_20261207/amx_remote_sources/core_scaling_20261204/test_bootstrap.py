"""Validate libnuma/SGLang startup with automatic OpenMP binding, before a full model load."""
from pathlib import Path
import ctypes,json,os,subprocess,sys
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"research/kda_system"))
from balanced_affinity import cpus_for
if len(sys.argv)>1:
 n=int(sys.argv[1]);requested=sorted(cpus_for(n));os.sched_setaffinity(0,requested)
 import torch
 torch.set_num_threads(n);torch.set_num_interop_threads(1)
 narrowed=sorted(os.sched_getaffinity(0))
 # libnuma must see the requested process mask when its globals initialize.
 os.sched_setaffinity(0,requested)
 import sgl_kernel
 os.sched_setaffinity(0,requested)
 lib=ctypes.CDLL("libnuma.so.1");lib.numa_parse_cpustring.restype=ctypes.c_void_p
 cpuids=",".join(map(str,requested));ptr=lib.numa_parse_cpustring(cpuids.encode())
 assert ptr,"libnuma rejects restored startup mask"
 lib.numa_bitmask_free.argtypes=[ctypes.c_void_p];lib.numa_bitmask_free(ptr)
 result=torch.ops.sgl_kernel.init_cpu_threads_env(cpuids)
 import core_binding
 check=core_binding.inspect_static(n)
 print(json.dumps({"cores":n,"initial_mask_after_torch":narrowed,"worker_check":check}))
else:
 rows=[]
 for n in (32,48,64,80):
  env={**os.environ,"OMP_NUM_THREADS":str(n),"MKL_NUM_THREADS":str(n),"AMX_CORE_STATIC_CORES":str(n),
   "OMP_PLACES":",".join("{"+str(c)+"}" for c in sorted(cpus_for(n))),"OMP_PROC_BIND":"true","OMP_THREAD_LIMIT":str(n)}
  env.pop("OMP_WAIT_POLICY",None)
  result=subprocess.run([sys.executable,str(HERE/"test_bootstrap.py"),str(n)],env=env,text=True,capture_output=True,check=True)
  rows.append(json.loads(result.stdout.strip().splitlines()[-1]));print("STATIC_BOOTSTRAP_VALID",n,flush=True)
 (ROOT/"reports/kda_system/core_scaling_20261204/bootstrap_validation.json").write_text(json.dumps({"complete":True,"records":rows},indent=2)+"\n")
