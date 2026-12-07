"""Validate the actual serving plugin and native bootstrap without loading model weights."""
from pathlib import Path
import json,os,subprocess,sys
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"research/kda_system"))
from balanced_affinity import cpus_for
status=max((ROOT/"reports/kda_system/core_scaling_20261204/serving").glob("pilot_99_c48_*/status.json"),key=lambda p:p.stat().st_mtime)
frozen=json.loads(status.read_text())["frozen_env"];rows=[]
program="""import sys,os,json,torch
assert "core_scaling_runtime" in sys.modules
from sglang.srt.distributed import bootstrap
assert bootstrap._init_cpu_threads_env.__name__=="restored_cpu_bootstrap"
assert hasattr(torch.ops.sgl_kernel.init_cpu_threads_env,"default")
n=int(os.environ["AMX_CORE_STATIC_CORES"])
cpus=sorted(map(int,os.environ["SGLANG_CPU_OMP_THREADS_BIND"].split(",")))
os.sched_setaffinity(0,cpus)
torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str,cpus)))
import core_binding
print("PLUGIN_CHECK_JSON",json.dumps(core_binding.inspect_static(n)))
"""
for n in (32,48,64,80):
 cpus=sorted(cpus_for(n))
 env={**os.environ,**frozen,"LD_PRELOAD":"","PYTHONPATH":str(HERE/"plugin"),"AMX_CORE_STATIC_CORES":str(n),
  "OMP_NUM_THREADS":str(n),"MKL_NUM_THREADS":str(n),"OMP_THREAD_LIMIT":str(n),"OMP_PROC_BIND":"true",
  "OMP_PLACES":",".join("{"+str(c)+"}" for c in cpus),"SGLANG_CPU_OMP_THREADS_BIND":",".join(map(str,cpus)),
  "OPENBLAS_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1"}
 def inherited_mask():os.sched_setaffinity(0,{cpus[0]})
 result=subprocess.run([sys.executable,"-c",program],env=env,text=True,capture_output=True,check=True,preexec_fn=inherited_mask)
 line=next(s for s in result.stdout.splitlines() if s.startswith("PLUGIN_CHECK_JSON "))
 rows.append(json.loads(line.split(" ",1)[1]))
 print("SERVING_PLUGIN_VALID",n,flush=True)
(ROOT/"reports/kda_system/core_scaling_20261204/plugin_validation.json").write_text(json.dumps({"complete":True,"records":rows},indent=2)+"\n")
