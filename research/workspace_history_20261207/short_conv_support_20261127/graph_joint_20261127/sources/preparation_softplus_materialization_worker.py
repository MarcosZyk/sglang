"""Actual unbounded-softplus materialization counterfactual at A3B dimensions.
Synthetic raw BF16 operands; no profiler and no trained-model timing claim.
Reference A/A and owned-storage in-place Torch compute the same expression.
Preparation, output release and surrounding cycles have direct clocks.
"""
from pathlib import Path
import os,sys,json,time,hashlib,random,statistics,ctypes,argparse
assert Path("/.dockerenv").exists()
ap=argparse.ArgumentParser();ap.add_argument("--rep",type=int,default=0);args=ap.parse_args()
ROOT=Path("/workspace");OUT=ROOT/"reports/kda_system/preparation_softplus_materialization_20261110"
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
 ["research/kda_system/preparation_softplus_materialization_worker.py","research/kda_system/flow_model_v6_runtime.py","research/kda_system/balanced_affinity.py"]},
 mapping=mapping,lower_bound=None,gate_branch="unbounded_softplus",raw_gate_layout="BF16[T,H*D]",H=32,D=128,arms=["reference_A","reference_B","inplace"],
 estimator="For each window, arithmetic midpoint of reference A/B medians divided by candidate median; GM windows. Output-release and complete cycle clocks measured separately.",
 baseline_gate_full_size_materializations=4,inplace_gate_full_size_materializations=1,
 elementwise_passes="Both retain BF16-cast/add/softplus/negative-factor-multiply; ownedout reuses only newly cast FP32 gate storage, never raw caller input. Factor negation remains before softplus in both arms.")
planpath.write_text(json.dumps(plan,indent=2)+"\n")
record=dict(complete=False,plan=plan,rows=[],binding=verify(64,cpus))
def save():target.write_text(json.dumps(record,indent=2)+"\n")
save()
import resource,math
def prepare(a,b,A,dt,idx,cu,T):
 gate=a.float().reshape(1,T,32,128)
 gate=gate+dt.float().reshape(1,1,32,128)
 factor=A.float().reshape(1,1,32,1).exp()
 gate=-factor*torch.nn.functional.softplus(gate)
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
 negative_factor=-factor
 torch.ops.aten.softplus.out(gate,1.0,20.0,out=gate)
 torch.mul(negative_factor,gate,out=gate)
 beta=b.float().reshape(T,32).sigmoid()
 ix=idx.to(torch.int32).contiguous();bound=cu.to(torch.int32).contiguous()
 gate=gate[0].contiguous();beta=beta.contiguous()
 lengths=[int(z) for z in (bound[1:]-bound[:-1]).tolist()]
 slots=ix.tolist();positive=[l for l,s in zip(lengths,slots) if s>=0 and l>0]
 return gate,beta,ix,bound,lengths,slots,positive
for ci,(name,lengths) in enumerate(cases):
 T=sum(lengths);torch.manual_seed(seed+ci)
 a=torch.randn(T,32*128,dtype=torch.bfloat16);b=torch.randn(T,32,dtype=torch.bfloat16)
 A=torch.randn(32,dtype=torch.float32)*0.1;dt=torch.randn(32,128,dtype=torch.float32)*0.1
 initial_a=a.clone();initial_b=b.clone()
 idx=torch.arange(len(lengths),dtype=torch.int32);cu=torch.tensor([0]+list(__import__("itertools").accumulate(lengths)),dtype=torch.int32)
 reference=prepare(a,b,A,dt,idx,cu,T);candidate=inplace(a,b,A,dt,idx,cu,T)
 assert all(torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8)) if isinstance(x,torch.Tensor) else x==y for x,y in zip(reference,candidate))
 retained=candidate[0].clone();second=inplace(a,b,A,dt,idx,cu,T)
 assert candidate[0].data_ptr()!=second[0].data_ptr() and torch.equal(candidate[0],retained)
 assert torch.equal(a,initial_a) and torch.equal(b,initial_b)
 del candidate,second,retained,reference
 pred=torch.ones(1<<20,dtype=torch.float32)
 arms=plan["arms"]
 for arm in arms:
  for j in range(5):value=(inplace if arm=="inplace" else prepare)(a,b,A,dt,idx,cu,T);del value
 raw=[];orders=[]
 for w in range(3):
  order=arms.copy();rng.shuffle(order);orders.append(order)
  for arm in order:
   before=resource.getrusage(resource.RUSAGE_SELF)
   for j in range(10):
    s=time.perf_counter_ns();torch.add(pred,1.0,out=pred);p=time.perf_counter_ns()
    value=(inplace if arm=="inplace" else prepare)(a,b,A,dt,idx,cu,T);e=time.perf_counter_ns()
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
 row=dict(name=name,lengths=lengths,T=T,orders=orders,raw_samples=raw,window_medians_ms=medians,ratios=ratios,
          staged_bitwise=True,fresh_output_ownership=True,caller_inputs_unchanged=True,lifetime=True)
 record["rows"].append(row);save()
 print("SOFTPLUS MATERIALIZATION",name,{k:round(v["GM"],4) for k,v in ratios.items()},flush=True)
 del a,b,A,dt,idx,cu,pred,initial_a,initial_b
record["complete"]=True;record["lifetime_final"]=lifetime();save()
print("SOFTPLUS MATERIALIZATION COMPLETE",str(target),flush=True)
