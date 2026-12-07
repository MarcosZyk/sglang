"""Exact-math gate producer comparison at A3B dimensions.
Synthetic raw BF16 operands; no profiler and no trained-model timing claim.
Reference A/A and owned-storage in-place Torch compute the same expression.
Preparation, output release and surrounding cycles have direct clocks.
"""
from pathlib import Path
import os,sys,json,time,hashlib,random,statistics,ctypes,argparse
assert Path("/.dockerenv").exists()
ap=argparse.ArgumentParser();ap.add_argument("--rep",type=int,default=0);args=ap.parse_args()
ROOT=Path("/workspace");OUT=ROOT/"reports/kda_system/preparation_fused_v3_comparison_20261110"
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

cases=[("decode_B4",[1,1,1,1]),("prefill_B1",[1286]),("prefill_tail",[1048]),("prefill_ragged_first",[326,624,1286,1860])]
seed=45211+args.rep;rng=random.Random(seed);rng.shuffle(cases)
plan=dict(frozen_before_timing=True,seed=seed,rep=args.rep,cases=cases,windows=3,calls_per_window=10,
 scope="Synthetic BF16 raw gates at actual A3B dimensions. Single-factor temporary-materialization counterfactual, exact Torch expression order; no full model timing. Profiling disabled. One fresh output per call; no input mutation.",
 hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
 ["research/kda_system/preparation_fused_v3_comparison_worker.py","research/kda_system/flow_model_v6_runtime.py","research/kda_system/balanced_affinity.py","research/kda_system/fused_gate_v2_20261110/kda_fused_gate.cpp",".cache/torch_extensions/kda_fused_gate_probe_v2_20261110/kda_fused_gate_probe_v2_20261110.so","reports/kda_system/fused_gate_v2_20261110/validation.json","research/kda_system/fused_gate_v3_20261110/kda_fused_gate.cpp",".cache/torch_extensions/kda_fused_gate_probe_v3_20261110/kda_fused_gate_probe_v3_20261110.so","reports/kda_system/fused_gate_v3_20261110/validation.json","reports/kda_system/fused_gate_v3_20261110/source_audit.json"]},
 mapping=mapping,lower_bound=-5,H=32,D=128,arms=["reference_A","reference_B","inplace","fused_v2","fused_v3"],
 estimator="For each window, arithmetic midpoint of reference A/B medians divided by candidate median; GM windows. Output-release and complete cycle clocks measured separately.",
 baseline_gate_full_size_materializations=5,inplace_gate_full_size_materializations=1,
 elementwise_passes="Eager and inplace retain cast/add/multiply/sigmoid/scale passes; fused evaluates one row in one pass with identical rounding. All outputs fresh.")
planpath.write_text(json.dumps(plan,indent=2)+"\n")
record=dict(complete=False,plan=plan,rows=[],binding=verify(64,cpus))
def save():target.write_text(json.dumps(record,indent=2)+"\n")
import resource,math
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

def inplace(a,b,A,dt,idx,cu,T):
 assert a.dtype==torch.bfloat16,"Own fresh cast storage before mutation"
 gate=a.float().reshape(1,T,32,128)
 gate.add_(dt.float().reshape(1,1,32,128))
 factor=A.float().reshape(1,1,32,1).exp()
 gate.mul_(factor);gate.sigmoid_();gate.mul_(-5.0)
 beta=b.float().reshape(T,32).sigmoid()
 ix=idx.to(torch.int32).contiguous();bound=cu.to(torch.int32).contiguous()
 gate=gate[0].contiguous();beta=beta.contiguous()
 lengths=[int(z) for z in (bound[1:]-bound[:-1]).tolist()]
 slots=ix.tolist();positive=[l for l,s in zip(lengths,slots) if s>=0 and l>0]
 return gate,beta,ix,bound,lengths,slots,positive
torch.ops.load_library(str(ROOT/".cache/torch_extensions/kda_fused_gate_probe_v2_20261110/kda_fused_gate_probe_v2_20261110.so"))
def fused(a,b,A,dt,idx,cu,T,version=2):
 factor=A.float().reshape(32).exp()
 gate=getattr(torch.ops,f"kda_fused_gate_probe_v{version}_20261110").gate(a,dt.float().reshape(32,128).contiguous(),factor,-5.0)
 beta=b.float().reshape(T,32).sigmoid()
 ix=idx.to(torch.int32).contiguous();bound=cu.to(torch.int32).contiguous()
 gate=gate.contiguous();beta=beta.contiguous()
 lengths=[int(z) for z in (bound[1:]-bound[:-1]).tolist()]
 slots=ix.tolist();positive=[l for l,s in zip(lengths,slots) if s>=0 and l>0]
 return gate,beta,ix,bound,lengths,slots,positive
torch.ops.load_library(str(ROOT/".cache/torch_extensions/kda_fused_gate_probe_v3_20261110/kda_fused_gate_probe_v3_20261110.so"))
def fused_v2(*args):return fused(*args,version=2)
def fused_v3(*args):return fused(*args,version=3)
for ci,(name,lengths) in enumerate(cases):
 T=sum(lengths);torch.manual_seed(seed+ci)
 a=torch.randn(T,32,128,dtype=torch.bfloat16);b=torch.randn(T,32,dtype=torch.bfloat16)
 A=torch.randn(32,dtype=torch.float32)*0.1;dt=torch.randn(32,128,dtype=torch.float32)*0.1
 initial_a=a.clone();initial_b=b.clone()
 idx=torch.arange(len(lengths),dtype=torch.int32);cu=torch.tensor([0]+list(__import__("itertools").accumulate(lengths)),dtype=torch.int32)
 reference=prepare(a,b,A,dt,idx,cu,T);candidate=inplace(a,b,A,dt,idx,cu,T)
 assert all(torch.equal(x,y) if isinstance(x,torch.Tensor) else x==y for x,y in zip(reference,candidate))
 retained=candidate[0].clone();second=inplace(a,b,A,dt,idx,cu,T)
 assert candidate[0].data_ptr()!=second[0].data_ptr() and torch.equal(candidate[0],retained)
 assert torch.equal(a,initial_a) and torch.equal(b,initial_b)
 fused_first=fused_v3(a,b,A,dt,idx,cu,T);fused_second=fused_v3(a,b,A,dt,idx,cu,T)
 assert all(torch.equal(x,y) if isinstance(x,torch.Tensor) else x==y for x,y in zip(reference,fused_first))
 assert fused_first[0].data_ptr()!=fused_second[0].data_ptr() and torch.equal(fused_first[0],fused_second[0])
 del candidate,second,retained,reference,fused_first,fused_second
 pred=torch.ones(1<<20,dtype=torch.float32)
 arms=plan["arms"]
 for arm in arms:
  for j in range(5):value=(inplace if arm=="inplace" else fused_v2 if arm=="fused_v2" else fused_v3 if arm=="fused_v3" else prepare)(a,b,A,dt,idx,cu,T);del value
 raw=[];orders=[]
 for w in range(3):
  order=arms.copy();rng.shuffle(order);orders.append(order)
  for arm in order:
   before=resource.getrusage(resource.RUSAGE_SELF)
   for j in range(10):
    s=time.perf_counter_ns();torch.add(pred,1.0,out=pred);p=time.perf_counter_ns()
    value=(inplace if arm=="inplace" else fused_v2 if arm=="fused_v2" else fused_v3 if arm=="fused_v3" else prepare)(a,b,A,dt,idx,cu,T);e=time.perf_counter_ns()
    del value;d=time.perf_counter_ns()
    torch.add(pred,1.0,out=pred);end=time.perf_counter_ns()
    raw.append(dict(arm=arm,window=w,call=j,predecessor_ns=p-s,preparation_ns=e-p,
      result_release_ns=d-e,preparation_release_ns=d-p,successor_ns=end-d,cycle_ns=end-s))
   after=resource.getrusage(resource.RUSAGE_SELF)
   for row in raw[-10:]:
    row.update(window_minor_faults=after.ru_minflt-before.ru_minflt,
               window_major_faults=after.ru_majflt-before.ru_majflt,
               window_voluntary_switches=after.ru_nvcsw-before.ru_nvcsw)
   assert lifetime()
 assert torch.equal(a,initial_a) and torch.equal(b,initial_b)
 ratios={}
 medians={}
 for metric in ("preparation_ns","result_release_ns","preparation_release_ns","cycle_ns"):
  ms={arm:[statistics.median(x[metric]/1e6 for x in raw if x["arm"]==arm and x["window"]==w) for w in range(3)] for arm in arms}
  medians[metric]=ms
  paired=[(ms["reference_A"][w]+ms["reference_B"][w])/2/ms["inplace"][w] for w in range(3)]
  ratios[metric]=dict(window_ratios=paired,GM=math.exp(statistics.mean(math.log(x) for x in paired)))
 fused_ratios={}
 for metric,ms in medians.items():
  paired=[(ms["reference_A"][w]+ms["reference_B"][w])/2/ms["fused_v3"][w] for w in range(3)]
  control=[ms["inplace"][w]/ms["fused"][w] for w in range(3)]
  fused_ratios[metric]=dict(reference_window_ratios=paired,reference_GM=math.exp(statistics.mean(math.log(x) for x in paired)),inplace_window_ratios=control,inplace_GM=math.exp(statistics.mean(math.log(x) for x in control)))
 v2_v3_ratios={metric:dict(window_ratios=[ms["fused_v2"][w]/ms["fused_v3"][w] for w in range(3)],GM=math.exp(statistics.mean(math.log(ms["fused_v2"][w]/ms["fused_v3"][w]) for w in range(3)))) for metric,ms in medians.items()}
 row=dict(name=name,lengths=lengths,T=T,orders=orders,raw_samples=raw,window_medians_ms=medians,ratios=ratios,fused_ratios=fused_ratios,v2_v3_ratios=v2_v3_ratios,
          staged_bitwise=True,fresh_output_ownership=True,caller_inputs_unchanged=True,lifetime=True)
 record["rows"].append(row);save()
 print("FUSED V3 COMPARISON",name,{k:{"reference":round(v["reference_GM"],4),"inplace":round(v["inplace_GM"],4)} for k,v in fused_ratios.items()},flush=True)
 del a,b,A,dt,idx,cu,pred,initial_a,initial_b
record["complete"]=True;record["lifetime_final"]=lifetime();save()
print("FUSED COMPARISON COMPLETE",str(target),flush=True)
