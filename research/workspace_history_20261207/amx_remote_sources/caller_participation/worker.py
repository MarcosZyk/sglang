"""Minimal isolated caller-role validation / B1-B4 Torch64 sandwich.

Never builds. Root must run inside a serialized, affinity-verified benchmark
wrapper. Validation and timing use separate processes to keep thread-test
history out of timing. No changes to frozen primary libraries.
"""
from pathlib import Path
import argparse, concurrent.futures, ctypes, datetime, hashlib, json, os, random, resource, statistics, sys, time

ROOT=Path("/workspace")
SRC=ROOT/"research/kda_system/caller_participation"
DEFAULT_OUT=ROOT/"reports/kda_system/caller_participation_20261110"
PRIMARY=ROOT/".cache/torch_extensions/kda_flow/kda_flow.so"
PROBE=ROOT/".cache/torch_extensions/kda_executor_probe/kda_executor_probe.so"
TRACE=ROOT/"reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(path,data):path.write_text(json.dumps(data,indent=2)+"\n")

def initialize():
 assert Path("/.dockerenv").exists()
 assert not os.environ.get("LD_PRELOAD")
 build=json.loads((DEFAULT_OUT/"build.json").read_text())
 assert build["complete"]
 for rel,expected in build["hashes"].items():assert sha(ROOT/rel)==expected,rel
 for rel,expected in build["frozen_primary_unchanged"].items():assert sha(ROOT/rel)==expected,rel
 sys.path.insert(0,str(ROOT/"research/kda_system"))
 from balanced_affinity import configure,verify
 cpus=configure(64)
 # Match the accepted SGLang model launch. Keep the full caller mask until
 # libnuma/SGinit, then SG owns ascending logical OpenMP worker assignment.
 os.environ.update(OMP_PROC_BIND="false",SGLANG_CPU_OMP_THREADS_BIND=",".join(map(str,cpus)))
 import torch
 torch.set_num_threads(64);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
 import sgl_kernel
 assert os.sched_getaffinity(0)==set(cpus),"Torch/CPU-kernel import narrowed pre-SG caller mask"
 numa=ctypes.CDLL("libnuma.so.1")
 numa.numa_parse_cpustring.argtypes=[ctypes.c_char_p];numa.numa_parse_cpustring.restype=ctypes.c_void_p
 numa.numa_bitmask_free.argtypes=[ctypes.c_void_p];numa.numa_bitmask_free.restype=None
 parsed=numa.numa_parse_cpustring(",".join(map(str,cpus)).encode())
 assert parsed,"libnuma parser rejected the allocated64 CPU list before SGinit"
 numa.numa_bitmask_free(parsed)
 torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str,cpus)))
 affinity=verify(64,cpus)
 assert affinity["worker_cpus"]==sorted(cpus),affinity
 assert os.sched_getaffinity(0)=={cpus[0]}
 torch.ops.load_library(str(PRIMARY))
 library=ROOT/".cache/torch_extensions/kda_caller_probe_20261110/kda_caller_probe_20261110.so"
 torch.ops.load_library(str(library))
 torch.ops.load_library(str(PROBE))
 original_team=torch.ops.kda_executor_probe.omp_mapping(64).tolist()
 assert [r[2] for r in original_team]==sorted(cpus) and all(r[3]==1 for r in original_team)
 mappings={};setup={}
 op=torch.ops.kda_caller_probe_20261110
 for workers in [8,16]:
  for name,kind in [("clone_all",1),("clone_caller",2)]:
   begin=time.perf_counter_ns();m=op.mapping(workers,kind).tolist()
   setup[f"{name}_W{workers}"]=dict(cold_wall_ms=(time.perf_counter_ns()-begin)/1e6,
                                   constructor_ns=op.setup_ns(workers,kind))
   assert [r[1] for r in m]==cpus[:workers]
   assert all(r[1]==r[2] and r[3]==1 for r in m)
   if kind==2:assert m[0][4]==op.metadata().tolist()[0]
   mappings[f"{name}_W{workers}"]=m
  begin=time.perf_counter_ns();m=torch.ops.kda_flow.mapping_pool(workers).tolist()
  setup[f"primary_W{workers}"]=dict(cold_wall_ms=(time.perf_counter_ns()-begin)/1e6,
                                  constructor_ns=torch.ops.kda_flow.pool_setup_ns(workers))
  assert [r[1] for r in m]==cpus[:workers] and all(r[1]==r[2] and r[3]==1 for r in m)
  mappings[f"primary_W{workers}"]=m
 trace=torch.load(TRACE,weights_only=True)
 context=dict(affinity=affinity,caller_cpu0=cpus[0],pool_mapping=mappings,pool_setup=setup,
              original_omp_team=original_team,library_sha256=sha(library),
              primary_sha256=sha(PRIMARY),probe_sha256=sha(PROBE),trace_sha256=sha(TRACE),
              worker_source_sha256=sha(Path(__file__)),build_source_audit=build["source_audit"])
 return torch,trace,cpus,context

def team_check(context):
 rows=[]
 for worker,tid,cpu,mask_count,team in context["original_omp_team"]:
  status=Path(f"/proc/self/task/{tid}/status")
  if not status.exists():rows.append(dict(worker=worker,tid=tid,alive=False,valid=False));continue
  mask=next(l.split(":",1)[1].strip() for l in status.read_text().splitlines()
            if l.startswith("Cpus_allowed_list:"))
  rows.append(dict(worker=worker,tid=tid,expected_cpu=cpu,mask=mask,alive=True,valid=mask==str(cpu)))
 assert all(r["valid"] for r in rows),rows
 return rows

def operands(torch,trace,lengths,noncompact=False):
 T=sum(lengths);ix=torch.arange(T)%4096
 q,k,v,g,b=[trace[n][ix].contiguous() for n in ["q","k","v","g","beta"]]
 if noncompact:
  tensors=[]
  for tensor in [q,k,v]:
   storage=torch.empty((T,64,128),dtype=torch.bfloat16)
   view=storage[:,::2,:];view.copy_(tensor);tensors.append(view)
  q,k,v=tensors
 cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32)
 return q,k,v,g,b,cu

def calls_for(torch,args,pool,idx,cu,workers,layers=1):
 q,k,v,g,b=args
 def reference(j):return torch.ops.kda_flow.reference(q,k,v,g,b,pool[j%layers],idx,cu,32,7,31)
 def primary(j):return torch.ops.kda_flow.decode_pool(q,k,v,g,b,pool[j%layers],idx,cu,128,workers,0)
 def clone(j,kind):return torch.ops.kda_caller_probe_20261110.decode(q,k,v,g,b,pool[j%layers],idx,cu,workers,kind)
 return dict(baseline_A=reference,baseline_B=reference,primary_pool=primary,
             clone_all=lambda j:clone(j,1),clone_caller=lambda j:clone(j,2))

def validate(torch,trace,cpus,context):
 records=[];op=torch.ops.kda_caller_probe_20261110
 for lengths,indices in [([1],[0]),([1,1,1,1],[0,1,2,3]),([1,3,16,0],[2,0,-1,1])]:
  for workers in [8,16]:
   for noncompact in [False,True]:
    q,k,v,g,b,cu=operands(torch,trace,lengths,noncompact)
    idx=torch.tensor(indices,dtype=torch.int32)
    torch.manual_seed(20261111)
    initial=torch.randn(1,6,32,128,128)*.01;pool=initial.clone()
    calls=calls_for(torch,(q,k,v,g,b),pool,idx,cu,workers)
    expected=[];pool.copy_(initial)
    for j in range(4):expected.append(calls["baseline_A"](j)[0].clone())
    expected_state=pool.clone()
    for name,call in calls.items():
     pool.copy_(initial);live=[];snapshots=[]
     before=op.metadata().tolist()
     for j in range(4):
      output,returned_state=call(j)
      assert returned_state.data_ptr()==pool[0].data_ptr()
      live.append(output);snapshots.append(output.clone())
     after=op.metadata().tolist()
     assert before[0:3]==after[0:3] and before[3:5]==after[3:5],(name,before,after)
     assert all(torch.equal(x,y) for x,y in zip(live,expected)),(lengths,name)
     assert all(torch.equal(x,y) for x,y in zip(live,snapshots)),"live output overwritten"
     assert torch.equal(pool,expected_state),(lengths,name,"continued state")
    records.append(dict(lengths=lengths,indices=indices,workers=workers,
                        noncompact=noncompact,all_arms_bitwise=True,continued_steps=4,live_output_owned=True))
 # Invalid duplicate slots are rejected before mutation.
 q,k,v,g,b,cu=operands(torch,trace,[1,1])
 idx=torch.tensor([0,0],dtype=torch.int32)
 state=torch.randn(1,3,32,128,128)*.01;before=state.clone()
 for kind in [1,2]:
  rejected=False
  try:op.decode(q,k,v,g,b,state[0],idx,cu,8,kind)
  except RuntimeError:rejected=True
  assert rejected and torch.equal(state,before)
 # Caller-affinity rejection cannot publish state-writing callbacks.
 q,k,v,g,b,cu=operands(torch,trace,[1])
 idx=torch.tensor([0],dtype=torch.int32);state=torch.randn(3,32,128,128)*.01;before=state.clone()
 old_mask=os.sched_getaffinity(0)
 try:
  os.sched_setaffinity(0,{cpus[1]})
  rejected=False
  try:op.decode(q,k,v,g,b,state,idx,cu,8,2)
  except RuntimeError:rejected=True
  assert rejected
 finally:os.sched_setaffinity(0,old_mask)
 assert torch.equal(state,before),"affinity failure mutated state"
 # Both caller0 and background-worker exceptions finish all callbacks, release
 # callable captures, restore the executor, and permit a succeeding job.
 exceptions=[]
 for workers in [8,16]:
  for kind in [1,2]:
   for throw_task in [0,64//workers]:
    result=op.exception_lifetime(workers,kind,throw_task).tolist()
    assert result[0]==1 and result[1]==0 and result[2]==1 and result[4]==64
    exceptions.append(dict(workers=workers,kind=kind,throw_task=throw_task,result=result))
 # Concurrent private calls use independent state/output. Inputs and expected
 # trajectories are prepared before entering threads.
 q,k,v,g,b,cu=operands(torch,trace,[1])
 idx=torch.tensor([0],dtype=torch.int32);initial=torch.randn(2,32,128,128)*.01
 expected_state=initial.clone();expected=[]
 for _ in range(3):
  expected.append(torch.ops.kda_flow.reference(q,k,v,g,b,expected_state,idx,cu,32,7,31)[0].clone())
 def concurrent_call(kind,workers):
  os.sched_setaffinity(0,{cpus[0]})
  own=initial.clone();outputs=[]
  for _ in range(3):outputs.append(op.decode(q,k,v,g,b,own,idx,cu,workers,kind)[0])
  assert all(torch.equal(x,y) for x,y in zip(outputs,expected))
  assert torch.equal(own,expected_state)
  return True
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
  futures=[executor.submit(concurrent_call,kind,workers) for kind,workers in [(1,8),(2,8),(1,16),(2,16)]]
  assert all(f.result(timeout=60) for f in futures)
 return dict(complete=True,utc=stamp(),scope="Correctness only; no research timing",
             checks=records,invalid_slots_rejected=True,wrong_caller_rejected_before_state_write=True,
             concurrent_calls=True,exception_lifetime=exceptions,
             original_omp_team_after=team_check(context),**context)

def benchmark(torch,trace,cpus,context,rep,out):
 validation=json.loads((DEFAULT_OUT/"validation.json").read_text())
 assert validation["complete"] and validation["worker_source_sha256"]==sha(Path(__file__))
 assert validation["library_sha256"]==context["library_sha256"]
 rng=random.Random(20261112+rep);rows=[]
 trigger_data=torch.ones(1<<20,dtype=torch.float32)
 def trigger():torch.add(trigger_data,1.,out=trigger_data)
 conditions=[dict(name="idle_0ms",idle_ms=0.),dict(name="idle_20ms",idle_ms=20.)]
 windows=3;calls_per_window=20;layers=20
 timing_fields=["sleep_actual_ms","predecessor_ms","core_ms","successor_ms",
                "cycle_ms","whole_cycle_ms","cycle_with_idle_ms"]
 record=dict(complete=False,rep=rep,cores=64,rows=rows,**context,
             conditions=conditions,windows_per_condition=windows,
             calls_per_arm_window=calls_per_window,layers=layers,
             measured_kda_calls=2*len(conditions)*5*windows*calls_per_window,
             intended_sleep_seconds=2*5*windows*calls_per_window*.020,
             condition_selection="0ms and20ms idle before Torch-add predecessor; "
                                 "preselected from an independent idle pilot, not caller results",
             timing_definition=dict(
               sleep_actual_ms="Observed pre-predecessor idle duration, including timer overhead",
               predecessor_ms="SG-bound Torch64 add immediately before KDA",
               core_ms="Complete KDA dispatch, including allocation/validation",
               successor_ms="SG-bound Torch64 add immediately after KDA",
               cycle_ms="KDA plus contiguous successor, excluding predecessor/idle",
               whole_cycle_ms="Predecessor plus KDA plus successor, excluding intentional idle",
               cycle_with_idle_ms="Idle plus predecessor plus KDA plus successor"),
             scope="B1/W8 and B4/W16; common FP32 decode math,20 rotating state layers, "
                   "two preselected idle conditions before real SG-bound Torch64 predecessor. "
                   "Primary reference A/A,primary pool,clone-all,clone-caller. "
                   "Caller-role/dispatch-stress hypothesis; not model/E2E or a cache/handoff attribution.")
 def save():write(out,record)
 plan_path=out.with_name(out.stem+"_plan.json")
 assert not plan_path.exists()
 plan=dict(frozen_before_new_timing=True,created_utc=stamp(),rep=rep,
           conditions=conditions,cases=[dict(B=1,workers=8),dict(B=4,workers=16)],
           windows=windows,calls_per_window=calls_per_window,layers=layers,
           expected_timed_calls=record["measured_kda_calls"],
           arms=["baseline_A","baseline_B","primary_pool","clone_all","clone_caller"],
           validation_sha256=sha(DEFAULT_OUT/"validation.json"),
           worker_source_sha256=sha(Path(__file__)),
           library_sha256=context["library_sha256"],
           primary_sha256=context["primary_sha256"],
           probe_sha256=context["probe_sha256"],trace_sha256=context["trace_sha256"],
           condition_selection=record["condition_selection"])
 write(plan_path,plan)
 record["plan_sha256"]=sha(plan_path)
 save()
 for B,workers in [(1,8),(4,16)]:
  q,k,v,g,b,cu=operands(torch,trace,[1]*B);idx=torch.arange(B,dtype=torch.int32)
  torch.manual_seed(20261112);initial=torch.randn(layers,B+1,32,128,128)*.01;pool=initial.clone()
  def reset():pool.copy_(initial)
  calls=calls_for(torch,(q,k,v,g,b),pool,idx,cu,workers,layers)
  # Same cold setup, correctness check and untimed warmup for every arm.
  # Each measured window traverses the full20-state ring exactly once.
  reset();expected=[calls["baseline_A"](j)[0].clone() for j in range(layers)];expected_state=pool.clone()
  for name,call in calls.items():
   reset();actual=[call(j)[0].clone() for j in range(layers)]
   assert all(torch.equal(x,y) for x,y in zip(actual,expected)) and torch.equal(pool,expected_state),name
   reset()
   for j in range(4):trigger();call(j);trigger()
  condition_order=list(conditions);rng.shuffle(condition_order)
  for condition in condition_order:
   idle_ms=condition["idle_ms"]
   samples={name:[] for name in calls};orders=[]
   for window in range(windows):
    order=list(calls);rng.shuffle(order);orders.append(order)
    for name in order:
     reset();raw={key:[] for key in timing_fields};retained=[]
     usage_before=resource.getrusage(resource.RUSAGE_SELF)
     for j in range(calls_per_window):
      sleep_begin=time.perf_counter_ns()
      if idle_ms:time.sleep(idle_ms/1000.)
      predecessor_begin=time.perf_counter_ns()
      trigger();core_begin=time.perf_counter_ns()
      result=calls[name](j);successor_begin=time.perf_counter_ns()
      trigger();stop=time.perf_counter_ns()
      raw["sleep_actual_ms"].append((predecessor_begin-sleep_begin)/1e6)
      raw["predecessor_ms"].append((core_begin-predecessor_begin)/1e6)
      raw["core_ms"].append((successor_begin-core_begin)/1e6)
      raw["successor_ms"].append((stop-successor_begin)/1e6)
      raw["cycle_ms"].append((stop-core_begin)/1e6)
      raw["whole_cycle_ms"].append((stop-predecessor_begin)/1e6)
      raw["cycle_with_idle_ms"].append((stop-sleep_begin)/1e6)
      retained.append(result)
     usage=resource.getrusage(resource.RUSAGE_SELF)
     # Checks occur after all timed calls/counters, without a Torch clone or
     # another parallel operation inserted between KDA and its successor.
     outputs_bitwise=all(torch.equal(result[0],expected[j]) for j,result in enumerate(retained))
     final_state_bitwise=torch.equal(pool,expected_state)
     state_ownership=all(result[1].data_ptr()==pool[j].data_ptr() for j,result in enumerate(retained))
     assert outputs_bitwise and final_state_bitwise and state_ownership,(B,condition["name"],window,name)
     samples[name].append(dict(
       window=window,sleep_requested_ms=idle_ms,
       **{key:statistics.median(values) for key,values in raw.items()},
       **{"raw_"+key:values for key,values in raw.items()},
       outputs_bitwise=outputs_bitwise,final_state_bitwise=final_state_bitwise,
       returned_state_owned=state_ownership,verified_outputs=len(retained),
       minflt_per_call=(usage.ru_minflt-usage_before.ru_minflt)/calls_per_window,
       system_cpu_ms_per_cycle=(usage.ru_stime-usage_before.ru_stime)*1000/calls_per_window,
       voluntary_switches_per_cycle=(usage.ru_nvcsw-usage_before.ru_nvcsw)/calls_per_window,
       involuntary_switches_per_cycle=(usage.ru_nivcsw-usage_before.ru_nivcsw)/calls_per_window))
    team_check(context)
   rows.append(dict(B=B,workers=workers,H=32,D=128,layers=layers,bitwise=True,
       condition=condition,condition_order=[c["name"] for c in condition_order],orders=orders,
       variants={name:dict(
         **{"median_"+key:statistics.median(w[key] for w in values) for key in timing_fields},
         windows=values) for name,values in samples.items()}))
   save()
   print("CALLER PROBE",rep,B,condition["name"],
         {n:round(v["median_core_ms"],6) for n,v in rows[-1]["variants"].items()},flush=True)
 record.update(complete=True,finished_utc=stamp(),original_omp_team_after=team_check(context))
 save()

def main():
 parser=argparse.ArgumentParser();parser.add_argument("--mode",choices=["binding-only","validate","benchmark"],required=True)
 parser.add_argument("--rep",type=int,default=0);parser.add_argument("--out",type=Path,default=None)
 args=parser.parse_args()
 out=args.out or DEFAULT_OUT/("binding.json" if args.mode=="binding-only" else
                              "validation.json" if args.mode=="validate" else f"caller_r{args.rep}.json")
 assert not out.exists(),out
 torch,trace,cpus,context=initialize()
 if args.mode=="binding-only":
  write(out,dict(complete=True,utc=stamp(),scope="Binding/setup only; no KDA calls",
                 original_omp_team_after=team_check(context),**context))
  print("CALLER BINDING COMPLETE",flush=True)
 elif args.mode=="validate":write(out,validate(torch,trace,cpus,context));print("CALLER VALIDATION COMPLETE",flush=True)
 else:benchmark(torch,trace,cpus,context,args.rep,out)
if __name__=="__main__":main()
