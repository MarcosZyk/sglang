"""Bind real OpenMP workers at a quiescent model boundary. Docker only."""
from pathlib import Path
import ctypes,json,os,time
import torch
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
sysroot=ROOT/"research/kda_system"
import sys
sys.path.insert(0,str(sysroot))
from balanced_affinity import cpus_for
LIB=ctypes.CDLL(str(ROOT/".cache/experiment_build/core_scaling_20261204/binding.so"))
CURRENT=None
def inspect_static(n):
 global CURRENT
 assert int(os.environ["AMX_CORE_STATIC_CORES"])==n
 assert torch.get_num_threads()==n
 if CURRENT is not None:
  assert CURRENT["threads"]==n
  return CURRENT
 requested=cpus_for(n)
 gomp=ctypes.CDLL(str(Path(torch.__file__).parent/"lib/libgomp.so.1"))
 assert gomp.omp_get_max_threads()==n
 openmp_libraries=sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines() if "libgomp" in line})
 assert len(openmp_libraries)==1,openmp_libraries
 a=(ctypes.c_int*n)();counts=(ctypes.c_int*n)()
 LIB.inspect_workers(a,counts,ctypes.c_int(n))
 assert sorted(a)==sorted(requested) and all(x==1 for x in counts),(list(a),list(counts),requested)
 topology=[]
 for cpu in a:
  p=Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
  topology.append((int((p/"physical_package_id").read_text()),int((p/"core_id").read_text())))
 assert len(set(topology))==n
 CURRENT={"threads":n,"worker_cpus":list(a),"worker_affinity_counts":list(counts),
  "physical_cores":n,"OMP_WAIT_POLICY":os.environ.get("OMP_WAIT_POLICY","unset(runtime default)"),
  "omp_max_threads":gomp.omp_get_max_threads(),"openmp_libraries":openmp_libraries,
  "protocol":"Static process startup; inspect only; no thread reconfiguration in model path"}
 return CURRENT
def set_cores(n):
 global CURRENT
 assert Path("/.dockerenv").exists() and n in (32,48,64,80)
 if CURRENT is not None and CURRENT["threads"]==n:
  assert torch.get_num_threads()==n
  return CURRENT
 requested=cpus_for(n);started=time.perf_counter_ns()
 os.sched_setaffinity(0,requested)
 os.environ["OMP_NUM_THREADS"]=str(n);os.environ["MKL_NUM_THREADS"]=str(n)
 os.environ["SGLANG_CPU_OMP_THREADS_BIND"]=",".join(map(str,requested))
 torch.set_num_threads(n)
 a=(ctypes.c_int*n)();counts=(ctypes.c_int*n)();errors=(ctypes.c_int*n)();req=(ctypes.c_int*n)(*requested)
 LIB.bind_workers(req,a,counts,errors,ctypes.c_int(n))
 assert not any(errors) and list(a)==requested and all(x==1 for x in counts),(list(a),list(counts),list(errors),requested)
 LIB.inspect_workers(a,counts,ctypes.c_int(n))
 assert list(a)==requested and all(x==1 for x in counts)
 topology=[]
 for cpu in requested:
  p=Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
  topology.append((int((p/"physical_package_id").read_text()),int((p/"core_id").read_text())))
 assert len(set(topology))==n
 CURRENT={"threads":n,"worker_cpus":list(a),"worker_affinity_counts":list(counts),
  "physical_cores":n,"OMP_WAIT_POLICY":os.environ.get("OMP_WAIT_POLICY","unset(runtime default)"),
  "reconfiguration_ms":(time.perf_counter_ns()-started)/1e6}
 return CURRENT
