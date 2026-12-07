"""Third-round helpers: isolate address layout while preserving older evidence."""
from common_v2 import *
def setup_v3(cores):
 torch,trace,receipt,cpus=setup_v2(cores)
 build=json.loads((O/"BUILD_V3.json").read_text());assert build["complete"]
 for name,h in build["hashes"].items():assert sha(R/name)==h,name
 for name in ["kda_cache_v3","kda_cache_v3_profile"]:torch.ops.load_library(str(R/build["binaries"][name]))
 receipt["v3_build_sha256"]=sha(O/"BUILD_V3.json")
 torch.ops.load_library(str(R/".cache/torch_extensions/kda_gpu_port_v5_20261111/kda_gpu_port_v5.so"))
 receipt["GPU_CPU_port_binary_sha256"]=sha(R/".cache/torch_extensions/kda_gpu_port_v5_20261111/kda_gpu_port_v5.so")
 return torch,trace,receipt,cpus
def call_arm(torch,w,cores,arm):
 if arm["module"]=="kda_gpu_port_v5":
  return lambda _:torch.ops.kda_gpu_port_v5.core(*w["tensors"],w["state"],w["idx"],w["cu"],64,True,True)
 if arm.get("output_mode") is not None:
  assert len(w["lengths"])==1
  op=getattr(torch.ops,arm["module"]).reference_output
  return lambda _:op(*w["tensors"],w["state"],w["idx"],w["cu"],arm["chunk"],7,31+32*arm["variant"],arm["output_mode"])
 return call(torch,w,cores,arm["module"],arm["variant"],arm["chunk"])
def profiles_arm(torch,w,cores,arm,count=5):
 arm=dict(arm);arm["module"]={"kda_cache":"kda_cache_profile","kda_cache_v2":"kda_cache_v2_profile","kda_cache_v3":"kda_cache_v3_profile"}[arm["module"]]
 op=call_arm(torch,w,cores,arm)
 reset(w)
 for j in range(3):op(j)
 samples=[]
 for j in range(count):
  reset(w);t0=time.perf_counter_ns();op(j);t1=time.perf_counter_ns()
  rows=getattr(torch.ops,arm["module"]).get_profile().tolist();active=[r for r in rows if r[5]>0];critical=max(active,key=lambda r:r[4]+r[5])
  samples.append(dict(wall_ms=(t1-t0)/1e6,workers=active,critical_worker=critical,critical_phase_ms=[x*1000 for x in critical[10:]],
   critical_off_cpu_ms=max(0.,(critical[5]-critical[6])*1000),
   outside_parallel_wall_ms=(t1-t0)/1e6-(critical[4]+critical[5])*1000))
 return dict(arm=arm,phase_names=PHASES,samples=samples,scope="Separate profiling DSO. Outside-parallel duration includes output allocation/initialization, trace setup and post-worker completion; allocation-policy controls isolate their contribution.")
