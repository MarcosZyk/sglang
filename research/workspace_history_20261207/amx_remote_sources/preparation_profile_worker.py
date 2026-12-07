"""Stage-profile the shared KDA gate preparation at actual A3B dimensions.
Synthetic raw BF16 operands; this diagnostic is not a trained-model timing.
The uninstrumented whole-preparation and destruction clocks are separate from
the named-stage profiler, which necessarily changes lifetime and overhead.
"""
from pathlib import Path
import os,sys,json,time,hashlib,random,statistics,ctypes,argparse
assert Path("/.dockerenv").exists()
ap=argparse.ArgumentParser();ap.add_argument("--rep",type=int,default=0);args=ap.parse_args()
ROOT=Path("/workspace");OUT=ROOT/"reports/kda_system/preparation_profile_20261110"
OUT.mkdir(exist_ok=True);target=OUT/f"r{args.rep}.json";planpath=OUT/f"plan_r{args.rep}.json"
assert not target.exists() and not planpath.exists()
sys.path.insert(0,str(ROOT/"research/kda_system"))
from balanced_affinity import configure,verify
cpus=configure(64);os.environ["OMP_PROC_BIND"]="false"
os.environ["SGLANG_CPU_OMP_THREADS_BIND"]=",".join(map(str,cpus))
assert "torch" not in sys.modules
import torch
torch.set_num_threads(64);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
assert sorted(os.sched_getaffinity(0))==sorted(cpus)
import sgl_kernel
numa=ctypes.CDLL("libnuma.so.1")
numa.numa_parse_cpustring.argtypes=[ctypes.c_char_p];numa.numa_parse_cpustring.restype=ctypes.c_void_p
numa.numa_bitmask_free.argtypes=[ctypes.c_void_p]
ptr=numa.numa_parse_cpustring(",".join(map(str,cpus)).encode());assert ptr;numa.numa_bitmask_free(ptr)
torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str,cpus)))
torch.ops.load_library(str(ROOT/".cache/torch_extensions/kda_executor_probe/kda_executor_probe.so"))
mapping=torch.ops.kda_executor_probe.omp_mapping(64).tolist()
assert [r[2] for r in mapping]==sorted(cpus) and all(r[3]==1 for r in mapping)
def lifetime():
 return all(Path(f"/proc/self/task/{r[1]}").exists() and os.sched_getaffinity(r[1])=={r[2]} for r in mapping)
cases=[("decode_B1",[1]),("decode_B4",[1,1,1,1]),("prefill_B1",[1286]),
       ("prefill_tail",[1048]),("prefill_ragged_first",[326,624,1286,1860])]
seed=44211+args.rep;rng=random.Random(seed);rng.shuffle(cases)
paths=["research/kda_system/preparation_profile_worker.py",
       "research/kda_system/flow_model_v6_runtime.py",
       "research/kda_system/balanced_affinity.py",
       ".cache/torch_extensions/kda_executor_probe/kda_executor_probe.so"]
plan=dict(frozen_before_timing=True,seed=seed,rep=args.rep,cases=cases,windows=3,calls_per_window=12,
 scope="Synthetic raw BF16 gate/beta at actual model dimensions; CPU64 SG false+ascending binding. Preparation-only diagnostic, not trained activations/model/e2e. Named profile is separate from whole uninstrumented measurement.",
 hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},mapping=mapping,
 baseline_source="Exact safe-gate/activated-beta expression order from v6 adapter",
 estimator="Per-call clocks retained; window medians report boundary magnitude, no speedup claim.",
 lower_bound=-5.0,H=32,D=128)
planpath.write_text(json.dumps(plan,indent=2)+"\n")
record=dict(complete=False,plan=plan,rows=[],profile_events={},binding=verify(64,cpus))
def save():target.write_text(json.dumps(record,indent=2)+"\n")
save()
def prepare(a,b,A,dt,idx,cu,T):
 gate=a.float().reshape(1,T,32,128)
 gate=gate+dt.float().reshape(1,1,32,128)
 factor=A.float().reshape(1,1,32,1).exp()
 gate=-5.0*torch.sigmoid(factor*gate)
 beta=b.float().reshape(T,32).sigmoid()
 ix=idx.to(torch.int32).contiguous();bound=cu.to(torch.int32).contiguous()
 gate=gate[0].contiguous();beta=beta.contiguous()
 lengths=[int(z) for z in (bound[1:]-bound[:-1]).tolist()]
 slots=ix.tolist();positive=[l for l,s in zip(lengths,slots) if s>=0 and l>0]
 return gate,beta,ix,bound,lengths,slots,positive
def staged(a,b,A,dt,idx,cu,T):
 stages={}
 def step(label,fun):
  s=time.perf_counter_ns()
  with torch.profiler.record_function(label):value=fun()
  stages[label]=time.perf_counter_ns()-s
  return value
 gate=step("01_gate_cast_view",lambda:a.float().reshape(1,T,32,128))
 gate=step("02_gate_bias",lambda:gate+dt.float().reshape(1,1,32,128))
 factor=step("03_factor_exp",lambda:A.float().reshape(1,1,32,1).exp())
 product=step("04_factor_gate_multiply",lambda:factor*gate)
 activated=step("05_gate_sigmoid",lambda:torch.sigmoid(product))
 gate=step("06_gate_scale",lambda:-5.0*activated)
 beta=step("07_beta_cast_sigmoid",lambda:b.float().reshape(T,32).sigmoid())
 ix,bound=step("08_metadata_cast",lambda:(idx.to(torch.int32).contiguous(),cu.to(torch.int32).contiguous()))
 gate,beta=step("09_result_view_contiguous",lambda:(gate[0].contiguous(),beta.contiguous()))
 lengths,slots=step("10_cpu_metadata_lists",lambda:([int(z) for z in (bound[1:]-bound[:-1]).tolist()],ix.tolist()))
 positive=[l for l,s in zip(lengths,slots) if s>=0 and l>0]
 return (gate,beta,ix,bound,lengths,slots,positive),stages
for ci,(name,lengths) in enumerate(cases):
 T=sum(lengths);torch.manual_seed(seed+ci)
 a=torch.randn(T,32,128,dtype=torch.bfloat16)
 b=torch.randn(T,32,dtype=torch.bfloat16)
 A=torch.randn(32,dtype=torch.float32)*0.1
 dt=torch.randn(32,128,dtype=torch.float32)*0.1
 idx=torch.arange(len(lengths),dtype=torch.int32);cu=torch.tensor([0]+list(__import__("itertools").accumulate(lengths)),dtype=torch.int32)
 ref=prepare(a,b,A,dt,idx,cu,T);actual,st=staged(a,b,A,dt,idx,cu,T)
 assert all(torch.equal(x,y) if isinstance(x,torch.Tensor) else x==y for x,y in zip(ref,actual))
 del ref,actual
 pred=torch.ones(1<<20,dtype=torch.float32)
 for j in range(5):value=prepare(a,b,A,dt,idx,cu,T);del value
 raw=[]
 for w in range(3):
  for j in range(12):
   s=time.perf_counter_ns();torch.add(pred,1.0,out=pred);p=time.perf_counter_ns()
   value=prepare(a,b,A,dt,idx,cu,T);e=time.perf_counter_ns()
   del value;d=time.perf_counter_ns()
   torch.add(pred,1.0,out=pred);end=time.perf_counter_ns()
   raw.append(dict(window=w,call=j,predecessor_ns=p-s,preparation_ns=e-p,
                   prepared_output_release_ns=d-e,successor_ns=end-d,cycle_ns=end-s))
 assert lifetime()
 row=dict(name=name,lengths=lengths,T=T,raw_input_dtype=str(a.dtype),raw_gate_stride=list(a.stride()),
          gate_elements=T*32*128,gate_fp32_bytes=T*32*128*4,raw_samples=raw,
          output_and_expression_staged_bitwise=True,lifetime=True,
          window_medians_ms={key:[statistics.median(r[key]/1e6 for r in raw if r["window"]==w) for w in range(3)]
             for key in ("preparation_ns","prepared_output_release_ns","cycle_ns")})
 record["rows"].append(row);save()
 print("PREPARATION PROFILE",name,row["window_medians_ms"],flush=True)
 if T in (4,4096):
  with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],record_shapes=True,profile_memory=True) as prof:
   result,stage_times=staged(a,b,A,dt,idx,cu,T)
   del result
  prof.export_chrome_trace(str(OUT/f"trace_{name}_r{args.rep}.json"))
  record["profile_events"][name]=dict(stage_direct_wall_ns=stage_times,
    diagnostic_only=True,events=[dict(key=x.key,count=x.count,self_cpu_time_us=x.self_cpu_time_total,
       inclusive_cpu_time_us=x.cpu_time_total,self_cpu_memory_bytes=x.self_cpu_memory_usage)
       for x in prof.key_averages() if x.key.startswith(("aten::","0","1"))])
  save()
 del a,b,A,dt,idx,cu,pred
record["complete"]=True;record["lifetime_final"]=lifetime();save()
print("PREPARATION PROFILE COMPLETE",str(target),flush=True)
