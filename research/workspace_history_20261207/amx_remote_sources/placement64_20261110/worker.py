"""Placement-only KDA validation and minimal frozen timing worker.
No builds; exact ascending SG64 team. Benchmark launch belongs to root.
"""
from pathlib import Path
import argparse,ctypes,datetime,hashlib,json,os,random,resource,statistics,sys,time
ROOT=Path("/workspace")
SRC=ROOT/"research/kda_system/placement64_20261110"
OUT=ROOT/"reports/kda_system/placement64_20261110"
NAME="kda_placement_probe_20261110"
TRACE=ROOT/"reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
PRIMARY=ROOT/".cache/torch_extensions/kda_flow/kda_flow.so"
CASES=[dict(name="B1_decode",lengths=[1]),dict(name="B1_append1048",lengths=[1048]),
       dict(name="B4_decode",lengths=[1,1,1,1])]
ARMS=["baseline_A","baseline_B","identity64","roundrobin64"]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write_new(p,d):
 assert not p.exists(),p
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2)+"\n")
def save(p,d):p.write_text(json.dumps(d,indent=2)+"\n")

def initialize():
 assert Path("/.dockerenv").exists() and not os.environ.get("LD_PRELOAD")
 build=json.loads((OUT/"build.json").read_text());assert build["complete"]
 for rel,h in {**build["hashes"],**build["frozen_primary_unchanged"]}.items():assert sha(ROOT/rel)==h,rel
 sys.path.insert(0,str(ROOT/"research/kda_system"))
 from balanced_affinity import configure,verify
 from placement64_plan import plan_mapping,mapping_tensors
 cpus=configure(64)
 os.environ.update(OMP_PROC_BIND="false",SGLANG_CPU_OMP_THREADS_BIND=",".join(map(str,cpus)))
 import torch
 torch.set_num_threads(64);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
 import sgl_kernel
 assert os.sched_getaffinity(0)==set(cpus),"Imports narrowed caller beforeSGinit"
 numa=ctypes.CDLL("libnuma.so.1")
 numa.numa_parse_cpustring.argtypes=[ctypes.c_char_p];numa.numa_parse_cpustring.restype=ctypes.c_void_p
 numa.numa_bitmask_free.argtypes=[ctypes.c_void_p];numa.numa_bitmask_free.restype=None
 parsed=numa.numa_parse_cpustring(",".join(map(str,cpus)).encode())
 assert parsed,"libnuma parse failed";numa.numa_bitmask_free(parsed)
 torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str,cpus)))
 affinity=verify(64,cpus)
 assert affinity["worker_cpus"]==sorted(cpus) and os.sched_getaffinity(0)=={cpus[0]}
 torch.ops.load_library(str(PRIMARY))
 library=ROOT/".cache/torch_extensions"/NAME/(NAME+".so")
 torch.ops.load_library(str(library));op=getattr(torch.ops,NAME)
 original=[r[:5] for r in op.mapping64().tolist()]
 assert [r[2] for r in original]==sorted(cpus) and all(r[3]==1 and r[4]==64 for r in original)
 plans={};diagnostics={}
 for jobs in [32,96,128]:
  plan=plan_mapping(original,cpus,jobs);identity,roundrobin=mapping_tensors(plan)
  for name,tensor,key in [("identity64",identity,"identity_assignments"),("roundrobin64",roundrobin,"permuted_assignments")]:
   rows=op.assignment64(jobs,tensor).tolist()
   assert len(rows)==64
   for row,expected in zip(rows,plan[key]):
    assert row[:5]==original[expected["worker"]]
    assert row[5:9]==[expected["bin"],expected["begin"],expected["end"],int(expected["active"])]
   diagnostics[f"J{jobs}_{name}"]=rows
  plans[str(jobs)]=plan
 base=plan_mapping(original,cpus,32);identity,roundrobin=mapping_tensors(base)
 trace=torch.load(TRACE,weights_only=True)
 context=dict(affinity=affinity,original_omp_team=original,cold_mapping_plans=plans,
      assignment_diagnostics=diagnostics,library_sha256=sha(library),primary_sha256=sha(PRIMARY),
      trace_sha256=sha(TRACE),worker_source_sha256=sha(Path(__file__)),
      builder_source_sha256=sha(SRC/"build.py"),planner_source_sha256=sha(ROOT/"research/kda_system/placement64_plan.py"),
      build_receipt_sha256=sha(OUT/"build.json"),build_source_audit=build["source_audit"],
      wrapper_source_sha256=sha(SRC/"run.sh"),lock_guard_source_sha256=sha(SRC/"lock_guard.py"),
      preselected_plan_doc_sha256=sha(SRC/"PLAN.md"),
      operand_scope="Length proxies using trained4096-token prefill activation rows and prepared FP32 state; "
                    "not captured1048 continuation or native decode trajectories",
      identities=dict(caller_tid=original[0][1],caller_cpu=original[0][2],
                      actual_order="ascending SG64",permutation_prefix=base["worker_for_bin"][:12]))
 return torch,op,trace,cpus,identity,roundrobin,context

def team_check(context):
 rows=[]
 for worker,tid,cpu,count,team in context["original_omp_team"]:
  p=Path(f"/proc/self/task/{tid}/status")
  assert p.exists(),("Original worker retired",tid)
  mask=next(s.split(":",1)[1].strip() for s in p.read_text().splitlines() if s.startswith("Cpus_allowed_list:"))
  rows.append(dict(worker=worker,tid=tid,cpu=cpu,mask=mask,valid=mask==str(cpu)))
 assert all(r["valid"] for r in rows)
 return rows

def operands(torch,trace,lengths,noncompact=False):
 T=sum(lengths);index=torch.arange(T)%4096
 q,k,v,g,b=[trace[n][index].contiguous() for n in ["q","k","v","g","beta"]]
 if noncompact:
  views=[]
  for tensor in [q,k,v]:
   storage=torch.empty((T,64,128),dtype=torch.bfloat16)
   view=storage[:,::2,:];view.copy_(tensor);views.append(view)
  q,k,v=views
 cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32)
 return (q,k,v,g,b),cu

def calls(torch,op,args,pool,indices,cu,identity,roundrobin,layers=1):
 q,k,v,g,b=args
 def ref(j):return torch.ops.kda_flow.reference(q,k,v,g,b,pool[j%layers],indices,cu,32,7,31)
 def clone(j,mapping):return op.run(q,k,v,g,b,pool[j%layers],indices,cu,mapping)
 return dict(baseline_A=ref,baseline_B=ref,identity64=lambda j:clone(j,identity),
             roundrobin64=lambda j:clone(j,roundrobin))

def validate(torch,op,trace,cpus,identity,roundrobin,context):
 checks=[]
 geometries=[([1],[0]),([1048],[0]),([1,1,1,1],[0,1,2,3]),
             ([1,3,16,0],[2,0,-1,1]),([0],[0]),
             ([0,1,0,3],[1,0,-1,2]),([17,0,33],[2,-1,0])]
 for lengths,slots in geometries:
  for noncompact in [False,True]:
   args,cu=operands(torch,trace,lengths,noncompact)
   idx=torch.tensor(slots,dtype=torch.int32)
   torch.manual_seed(20261114);initial=torch.randn(1,6,32,128,128)*.01;pool=initial.clone()
   funcs=calls(torch,op,args,pool,idx,cu,identity,roundrobin)
   expected=[]
   for j in range(4):expected.append(funcs["baseline_A"](j)[0].clone())
   expected_state=pool.clone()
   untouched=[slot for slot in range(6) if slot not in {s for s,L in zip(slots,lengths) if s>=0 and L>0}]
   assert all(torch.equal(expected_state[0,s],initial[0,s]) for s in untouched)
   for name,call in funcs.items():
    pool.copy_(initial);live=[];snap=[]
    for j in range(4):
     output,state=call(j);assert state.data_ptr()==pool[0].data_ptr()
     live.append(output);snap.append(output.clone())
    assert all(torch.equal(x,y) for x,y in zip(live,expected)),(lengths,noncompact,name,"outputs")
    assert all(torch.equal(x,y) for x,y in zip(live,snap)),(name,"live output")
    assert torch.equal(pool,expected_state),(lengths,noncompact,name,"state")
    assert all(torch.equal(pool[0,s],initial[0,s]) for s in untouched),(name,"unused state")
    q=args[0]
    for n,slot in enumerate(slots):
     if slot<0:
      for output in live:assert not torch.count_nonzero(output[int(cu[n]):int(cu[n+1])]).item()
   checks.append(dict(lengths=lengths,slots=slots,noncompact=noncompact,all_arms_bitwise=True,
                      continued_steps=4,output_owned=True,unused_states_unchanged=True))
 # All entry points reject duplicate live slots before any state update.
 args,cu=operands(torch,trace,[1,1]);idx=torch.tensor([0,0],dtype=torch.int32)
 state=torch.randn(1,3,32,128,128)*.01;before=state.clone()
 for name,call in calls(torch,op,args,state,idx,cu,identity,roundrobin).items():
  rejected=False
  try:call(0)
  except RuntimeError:rejected=True
  assert rejected and torch.equal(state,before),name
 # Invalid inverse mappings reject before publishing any state-writing callback.
 args,cu=operands(torch,trace,[1]);idx=torch.tensor([0],dtype=torch.int32)
 state=torch.randn(3,32,128,128)*.01;before=state.clone()
 bad=identity.clone();bad[1]=bad[0]
 for mapping in [bad,identity.to(torch.int32),identity[:63]]:
  rejected=False
  try:op.run(*args,state,idx,cu,mapping)
  except RuntimeError:rejected=True
  assert rejected and torch.equal(state,before)
 return dict(complete=True,utc=stamp(),checks=checks,duplicate_live_slots_rejected=True,
       bad_mapping_rejected_before_state_write=True,original_omp_team_after=team_check(context),
       scope="Untimed correctness only; no performance result",**context)

def benchmark(torch,op,trace,cpus,identity,roundrobin,context,rep,target):
 validation=json.loads((OUT/"validation.json").read_text())
 assert validation["complete"] and validation["worker_source_sha256"]==context["worker_source_sha256"]
 assert validation["library_sha256"]==context["library_sha256"]
 windows=3;count=20;layers=20;rng=random.Random(20261115+rep)
 plan=dict(frozen_before_new_timing=True,created_utc=stamp(),rep=rep,cases=CASES,arms=ARMS,
      model_threads=64,H=32,D=128,chunk=32,mode=7,tune=31,windows=windows,
      calls_per_window=count,layers=layers,expected_timed_calls=3*4*3*20,
      predecessor="SG-bound Torch64 add over1048576 FP32 values",idle_ms=0,
      selection="Three cases preselected from active-placement source audit before placement results",
      validation_sha256=sha(OUT/"validation.json"),**context)
 plan_path=OUT/f"placement_r{rep}_plan.json";write_new(plan_path,plan)
 rows=[];record=dict(complete=False,rep=rep,cores=64,rows=rows,plan_sha256=sha(plan_path),**context)
 write_new(target,record) # Preserve plan/incomplete record before KDA setup/warmup.
 trigger_data=torch.ones(1<<20,dtype=torch.float32)
 def trigger():torch.add(trigger_data,1.,out=trigger_data)
 fields=["predecessor_ms","core_ms","successor_ms","cycle_ms","whole_cycle_ms"]
 for case in CASES:
  lengths=case["lengths"];B=len(lengths)
  args,cu=operands(torch,trace,lengths);idx=torch.arange(B,dtype=torch.int32)
  torch.manual_seed(20261115);initial=torch.randn(layers,B+1,32,128,128)*.01;pool=initial.clone()
  def reset():pool.copy_(initial)
  funcs=calls(torch,op,args,pool,idx,cu,identity,roundrobin,layers)
  reset();expected=[funcs["baseline_A"](j)[0].clone() for j in range(layers)];expected_state=pool.clone()
  for name,call in funcs.items():
   reset();outputs=[call(j)[0].clone() for j in range(layers)]
   assert all(torch.equal(x,y) for x,y in zip(outputs,expected)) and torch.equal(pool,expected_state),name
   reset()
   for j in range(4):trigger();call(j);trigger()
  samples={name:[] for name in funcs};orders=[]
  for window in range(windows):
   order=list(funcs);rng.shuffle(order);orders.append(order)
   for name in order:
    reset();raw={f:[] for f in fields};retained=[]
    before=resource.getrusage(resource.RUSAGE_SELF)
    for j in range(count):
     begin=time.perf_counter_ns();trigger();core_begin=time.perf_counter_ns()
     result=funcs[name](j);successor_begin=time.perf_counter_ns()
     trigger();stop=time.perf_counter_ns()
     raw["predecessor_ms"].append((core_begin-begin)/1e6)
     raw["core_ms"].append((successor_begin-core_begin)/1e6)
     raw["successor_ms"].append((stop-successor_begin)/1e6)
     raw["cycle_ms"].append((stop-core_begin)/1e6)
     raw["whole_cycle_ms"].append((stop-begin)/1e6);retained.append(result)
    after=resource.getrusage(resource.RUSAGE_SELF)
    assert all(torch.equal(result[0],expected[j]) and result[1].data_ptr()==pool[j].data_ptr()
               for j,result in enumerate(retained)),(case["name"],name,window)
    assert torch.equal(pool,expected_state),(case["name"],name,window,"state")
    samples[name].append(dict(window=window,**{f:statistics.median(v) for f,v in raw.items()},
        **{"raw_"+f:v for f,v in raw.items()},outputs_bitwise=True,final_state_bitwise=True,
        returned_state_owned=True,verified_outputs=count,
        minflt_per_call=(after.ru_minflt-before.ru_minflt)/count,
        system_cpu_ms_per_cycle=(after.ru_stime-before.ru_stime)*1000/count,
        voluntary_switches_per_cycle=(after.ru_nvcsw-before.ru_nvcsw)/count,
        involuntary_switches_per_cycle=(after.ru_nivcsw-before.ru_nivcsw)/count))
   team_check(context)
  rows.append(dict(case=case,B=B,T=sum(lengths),jobs=B*32,orders=orders,
      variants={name:dict(**{"median_"+f:statistics.median(w[f] for w in values) for f in fields},
                          windows=values) for name,values in samples.items()}))
  save(target,record)
  print("PLACEMENT",rep,case["name"],{n:v["median_core_ms"] for n,v in rows[-1]["variants"].items()},flush=True)
 record.update(complete=True,finished_utc=stamp(),original_omp_team_after=team_check(context));save(target,record)

def main():
 p=argparse.ArgumentParser();p.add_argument("--mode",choices=["binding-only","validate","benchmark"],required=True)
 p.add_argument("--rep",type=int,default=0);p.add_argument("--out",type=Path)
 a=p.parse_args();target=a.out or OUT/("binding.json" if a.mode=="binding-only" else
                    "validation.json" if a.mode=="validate" else f"placement_r{a.rep}.json")
 assert not target.exists(),target
 torch,op,trace,cpus,identity,roundrobin,context=initialize()
 if a.mode=="binding-only":
  write_new(target,dict(complete=True,utc=stamp(),scope="Cold binding/assignment only; no KDA call",
                   original_omp_team_after=team_check(context),**context))
  print("PLACEMENT BINDING COMPLETE",flush=True)
 elif a.mode=="validate":
  write_new(target,validate(torch,op,trace,cpus,identity,roundrobin,context))
  print("PLACEMENT VALIDATION COMPLETE",flush=True)
 else:benchmark(torch,op,trace,cpus,identity,roundrobin,context,a.rep,target)
if __name__=="__main__":main()
