"""Only add a physical leading-dimension parameter to the frozen helper."""
import common as base
from common import *
DEFAULT=dict(base.DEFAULT,inverse_padding=0)
def key(p):return base.key(p)+"_P"+str(p.get("inverse_padding",0))
def grid():return [dict(p,inverse_padding=0) for p in base.grid()]
def setup(cores):
    torch,trace,receipt,cpus=base.setup(cores)
    b=json.loads((O/"BUILD_PADDED.json").read_text());assert b["complete"]
    for name,h in b["hashes"].items():assert sha(R/name)==h,name
    torch.ops.load_library(str(R/b["binary"]))
    receipt["padded_binary"]={"path":b["binary"],"sha256":sha(R/b["binary"])}
    return torch,trace,receipt,cpus
def call(torch,w,impl,p=None,profile=False,decode=False):
    if impl!="gpu_tuned":return base.call(torch,w,impl,p,profile,decode)
    p=p or DEFAULT
    args=(*w["x"],w["state"],w["idx"],w["cu"])
    extra=(p["chunk"],True,not decode,p["state_tile"],p["output_tile"],p["dot_n"],p.get("inverse_padding",0))
    if profile:return lambda _:torch.ops.kda_gpu_tuned_pad.forward(*args,extra[0],True,True,not decode,*extra[3:])
    return lambda _:torch.ops.kda_gpu_tuned_pad.core(*args,*extra)
def profiles(torch,w,p,iterations=3):
    samples={}
    for impl in ["gpu_default","gpu_tuned"]:
        op=call(torch,w,impl,p,profile=True)
        for _ in range(2):reset(w);op(0)
        rows=[]
        for _ in range(iterations):
            reset(w);t0=time.perf_counter_ns();out=op(0);t1=time.perf_counter_ns()
            rows.append({"wall_ms":(t1-t0)/1e6,"phase_ms":[float(x)*1000 for x in out[2].tolist()]})
        samples[impl]=rows
    return {"phase_names":["Q normalization","K normalization","prefix","diagonal coefficients","inter-coefficients + inverse","recompute","state + snapshots","readout"],
            "samples":samples,"scope":"Eight existing GPU stages, profiling excluded from numerical clocks"}
