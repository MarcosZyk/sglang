"""Shared inputs/timing utilities. Import Torch only after balanced affinity."""
from pathlib import Path
import datetime,hashlib,json,math,os,random,resource,statistics,sys,time
R=Path("/workspace");S=R/"research/kda_system/cache_tuning_20261111";O=R/"reports/kda_system/cache_tuning_20261111"
TRACE="reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
PHASES=["scratch allocation","chunk initialization","normalization + gates","incoming operand production","incoming packing","incoming GEMM","causal coefficients","triangular solve","readout packing + GEMM","output emission","outgoing operand production + packing","state decay","outgoing GEMM"]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,value):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+".tmp");tmp.write_text(json.dumps(value,indent=2)+"\n");tmp.replace(p)
def setup(cores):
 assert Path("/.dockerenv").exists() and not os.environ.get("LD_PRELOAD","")
 build=json.loads((O/"BUILD.json").read_text())
 for name,h in build["hashes"].items():assert sha(R/name)==h,name
 sys.path.insert(0,str(R/"research/kda_system"))
 from balanced_affinity import configure,verify
 cpus=configure(cores)
 import torch
 torch.set_num_threads(cores);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
 torch.ops.load_library(str(R/".cache/torch_extensions/kda_flow/kda_flow.so"))
 for name in ["kda_cache","kda_cache_profile"]:torch.ops.load_library(str(R/build["binaries"][name]))
 affinity=verify(cores,cpus)
 trace=torch.load(R/TRACE,weights_only=True)
 receipt=dict(cores=cores,pid=os.getpid(),affinity=affinity,torch_version=torch.__version__,trace_sha256=sha(R/TRACE),
  loaded_omp_libraries=sorted(set(x.split()[-1] for x in Path("/proc/self/maps").read_text().splitlines() if "libgomp" in x or "libiomp" in x)),utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 return torch,trace,receipt,cpus
def workload(torch,trace,lengths,seed=0,heads=None,nonzero=False,strided=False):
 ix=torch.arange(sum(lengths))%trace["q"].shape[0]
 tensors=[trace[x][ix].contiguous() for x in ["q","k","v","g","beta"]]
 if heads:
  tensors=[x[:,torch.arange(heads)%x.shape[1]].contiguous() for x in tensors]
 if strided:
  tensors[:3]=[torch.stack([x,torch.zeros_like(x)],2)[:,:,0,:] for x in tensors[:3]]
 H=tensors[0].shape[1];B=len(lengths)
 torch.manual_seed(seed)
 initial=torch.randn(B+2,H,128,128)*.01 if nonzero else torch.zeros(B+2,H,128,128)
 state=initial.clone();idx=torch.arange(B,dtype=torch.int32);cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32)
 return dict(tensors=tensors,initial=initial,state=state,idx=idx,cu=cu,H=H,lengths=lengths)
def call(torch,w,cores,module="kda_flow",variant=0,C=64,force_balanced=None):
 ragged=max(w["lengths"])>=2*max(1,min(w["lengths"])) and len(w["lengths"])*w["H"]>cores if w["lengths"] else False
 if force_balanced is not None:ragged=force_balanced
 op=getattr(getattr(torch.ops,module),"balanced" if ragged else "reference")
 return lambda _:op(*w["tensors"],w["state"],w["idx"],w["cu"],C,7,31+32*variant)
def reset(w):w["state"].copy_(w["initial"])
def error(torch,got,expected):
 d=got.double()-expected.double()
 return dict(finite=bool(got.isfinite().all()),bitwise=bool(torch.equal(got,expected)),max_abs=float(d.abs().max()) if d.numel() else 0.,normalized_rms=float(d.square().mean().sqrt()/expected.double().square().mean().sqrt().clamp_min(1e-12)) if d.numel() else 0.)
def correctness(torch,w,calls):
 reset(w);reference=calls[next(iter(calls))](0)[0].clone();reference_state=w["state"].clone();results={}
 for name,op in calls.items():
  reset(w);out=op(0)[0];oe,se=error(torch,out,reference),error(torch,w["state"],reference_state)
  assert oe["finite"] and se["finite"] and oe["normalized_rms"]<.02 and se["normalized_rms"]<.02,(name,oe,se)
  results[name]=dict(output=oe,state=se)
 return results
def schedstat():
 return [int(x) for x in Path(f"/proc/self/task/{os.getpid()}/schedstat").read_text().split()]
def measure(calls,w,rng,windows=7,count=5,warmups=2,trigger=None):
 samples={x:[] for x in calls};orders=[]
 for name,op in calls.items():
  reset(w)
  for j in range(3):
   if trigger:trigger()
   op(j)
   if trigger:trigger()
 for window in range(windows):
  order=list(calls);rng.shuffle(order);orders.append(order)
  for name in order:
   reset(w)
   for j in range(warmups):
    if trigger:trigger()
    calls[name](j)
    if trigger:trigger()
   reset(w);walls=[];caller_cpu=[];before=resource.getrusage(resource.RUSAGE_SELF);s0=schedstat()
   for j in range(count):
    if trigger:trigger()
    c0=time.thread_time_ns();t0=time.perf_counter_ns();calls[name](j);t1=time.perf_counter_ns();c1=time.thread_time_ns()
    walls.append((t1-t0)/1e6);caller_cpu.append((c1-c0)/1e6)
    if trigger:trigger()
   after=resource.getrusage(resource.RUSAGE_SELF);s1=schedstat()
   samples[name].append(dict(median_ms=statistics.median(walls),all_ms=walls,all_caller_cpu_ms=caller_cpu,
    process_cpu_ms=1000*((after.ru_utime+after.ru_stime)-(before.ru_utime+before.ru_stime)),caller_runqueue_ms=(s1[1]-s0[1])/1e6,
    minor_faults=after.ru_minflt-before.ru_minflt,voluntary_context_switches=after.ru_nvcsw-before.ru_nvcsw,involuntary_context_switches=after.ru_nivcsw-before.ru_nivcsw))
 return dict(orders=orders,variants={name:dict(median_ms=statistics.median(x["median_ms"] for x in rows),windows=rows) for name,rows in samples.items()})
def profiles(torch,w,cores,variant,C,count=5):
 op=call(torch,w,cores,"kda_cache_profile",variant,C)
 reset(w)
 for j in range(3):op(j)
 samples=[]
 for j in range(count):
  reset(w);t0=time.perf_counter_ns();op(j);t1=time.perf_counter_ns();rows=torch.ops.kda_cache_profile.get_profile().tolist()
  active=[r for r in rows if r[5]>0];critical=max(active,key=lambda r:r[4]+r[5])
  samples.append(dict(wall_ms=(t1-t0)/1e6,workers=active,critical_worker=critical,critical_phase_ms=[x*1000 for x in critical[10:]],
   aggregate_phase_cpu_observed_ms=[sum(r[10+p] for r in active)*1000 for p in range(len(PHASES))],
   critical_off_cpu_ms=max(0.,(critical[5]-critical[6])*1000)))
 return dict(variant=variant,chunk=C,phase_names=PHASES,worker_columns=["lo","hi","cpu","tid","relative_start_seconds","wall_seconds","thread_cpu_seconds","voluntary_context_switches","involuntary_context_switches","chunk_count"]+PHASES,samples=samples,
  scope="Separate observer-instrumented full-operator diagnosis. Phase counters are wall duration; worker CPU/off-CPU controls prevent attributing scheduling delays to arithmetic. Not the speedup denominator.")
def aa_gate(row):
 a=row["variants"]["current_A"]["median_ms"];b=row["variants"]["current_B"]["median_ms"];dev=max(a/b,b/a)-1.
 return dict(pass_gate=dev<=.05,max_relative_deviation=dev,limit=.05)
