"""Controlled complete-operator comparison; CPU library math is enabled in all arms."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,random,resource,statistics,sys,time
assert Path("/.dockerenv").exists()
R=Path("/workspace");S=R/"research/kda_system/gpu_naive_port_20261111";O=R/"reports/kda_system/gpu_naive_port_20261111/benchmark_verify"
p=argparse.ArgumentParser();p.add_argument("--cores",type=int,required=True);p.add_argument("--rep",type=int,required=True);a=p.parse_args()
plan_path=O/"plan.json";plan=json.loads(plan_path.read_text())
for name,expected in plan["hashes"].items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==expected,name
assert os.environ.get("LD_PRELOAD","")==""
sys.path.insert(0,str(R/"research/kda_system"))
from balanced_affinity import configure,verify
cpus=configure(a.cores)
import torch
torch.set_num_threads(a.cores);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
torch.ops.load_library(str(R/".cache/torch_extensions/kda_gpu_port_20261111/kda_gpu_port.so"))
torch.ops.load_library(str(R/".cache/torch_extensions/kda_flow/kda_flow.so"))
torch.ops.load_library(str(R/".cache/torch_extensions/kda_caller_probe_20261110/kda_caller_probe_20261110.so"))
affinity=verify(a.cores,cpus)
trace=torch.load(R/plan["trace"],weights_only=True)
def write(p,value):
 tmp=p.with_suffix(p.suffix+".tmp");tmp.write_text(json.dumps(value,indent=2)+"\n");tmp.replace(p)
def start_tick(pid):return Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19]
active=dict(pid=os.getpid(),start_tick=start_tick(os.getpid()),worker_rel=str(Path(__file__).relative_to(R)),cores=a.cores,rep=a.rep,complete=False,plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest())
write(O/"active_worker.json",active)
out=O/f"worker_c{a.cores}_r{a.rep}.json";assert not out.exists()
rng=random.Random(plan["seed"]+100*a.cores+a.rep)
rows=[];record=dict(complete=False,rows=rows,cores=a.cores,rep=a.rep,pid=os.getpid(),affinity=affinity,plan_sha256=active["plan_sha256"],torch_version=torch.__version__,loaded_omp_libraries=sorted(set(line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines() if "libgomp" in line or "libiomp" in line)),scope=plan["scope"])
write(out,record)
caller=None
if a.cores==64:
 begin=time.perf_counter_ns();mapping=torch.ops.kda_caller_probe_20261110.mapping(8,2).tolist()
 assert [row[1] for row in mapping]==cpus[:8] and all(row[2]==row[1] and row[3]==1 for row in mapping)
 assert mapping[0][4]==os.getpid() and len(set(row[4] for row in mapping))==8
 record["caller8"]=dict(mapping=mapping,cold_setup_ms=(time.perf_counter_ns()-begin)/1e6,setup_ns=torch.ops.kda_caller_probe_20261110.setup_ns(8,2),metadata=torch.ops.kda_caller_probe_20261110.metadata().tolist())
 write(out,record)
 verify(a.cores,cpus)
trigger_data=torch.ones(1<<20,dtype=torch.float32)
def trigger():torch.add(trigger_data,1.,out=trigger_data)
def schedstat():
 parts=Path("/proc/self/task/"+str(os.getpid())+"/schedstat").read_text().split()
 return [int(x) for x in parts]
def error(got,expected):
 delta=got.double()-expected.double()
 return dict(finite=bool(got.isfinite().all()),max_abs=float(delta.abs().max()) if delta.numel() else 0.,normalized_rms=float(delta.square().mean().sqrt()/expected.double().square().mean().sqrt().clamp_min(1e-12)) if delta.numel() else 0.)
def measure(calls,reset,count,condition):
 samples={name:[] for name in calls};orders=[]
 for name,call in calls.items():
  reset()
  for j in range(3):
   if condition=="torch_transition":trigger()
   call(j)
   if condition=="torch_transition":trigger()
 for window in range(plan["windows"]):
  order=list(calls);rng.shuffle(order);orders.append(order)
  for name in order:
   reset()
   for warm in range(plan["block_warmup_calls"]["decode" if condition=="torch_transition" else "prefill"]):
    if condition=="torch_transition":trigger()
    calls[name](warm)
    if condition=="torch_transition":trigger()
   reset();wall=[];cycles=[];before=resource.getrusage(resource.RUSAGE_SELF);s0=schedstat()
   for j in range(count):
    if condition=="torch_transition":trigger()
    t0=time.perf_counter_ns();calls[name](j);t1=time.perf_counter_ns()
    wall.append((t1-t0)/1e6)
    if condition=="torch_transition":
     trigger();t2=time.perf_counter_ns();cycles.append((t2-t0)/1e6)
   after=resource.getrusage(resource.RUSAGE_SELF);s1=schedstat()
   samples[name].append(dict(median_core_ms=statistics.median(wall),all_core_ms=wall,median_cycle_ms=statistics.median(cycles) if cycles else None,all_cycle_ms=cycles,minor_faults=after.ru_minflt-before.ru_minflt,process_cpu_ms=((after.ru_utime+after.ru_stime)-(before.ru_utime+before.ru_stime))*1000,caller_runqueue_ms=(s1[1]-s0[1])/1e6,voluntary_context_switches=after.ru_nvcsw-before.ru_nvcsw,involuntary_context_switches=after.ru_nivcsw-before.ru_nivcsw))
 return dict(condition=condition,count_per_window=count,orders=orders,variants={name:dict(median_core_ms=statistics.median(x["median_core_ms"] for x in windows),median_cycle_ms=statistics.median(x["median_cycle_ms"] for x in windows) if condition=="torch_transition" else None,windows=windows) for name,windows in samples.items()})
def accepted(e):return e["finite"] and e["normalized_rms"]<.03
prefills=[x for x in plan["prefill_cases"] if x["name"] in plan["selected_by_core"][str(a.cores)]["prefill"]]
for case in prefills:
 lengths=case["lengths"];T=sum(lengths);B=len(lengths);ix=torch.arange(T)%trace["q"].shape[0]
 q,k,v,g,beta=[trace[name][ix].contiguous() for name in ["q","k","v","g","beta"]]
 H=q.shape[1];initial=torch.zeros(B+2,H,128,128);pool=initial.clone()
 idx=torch.arange(B,dtype=torch.int32);cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32)
 def reset():pool.copy_(initial)
 ragged=max(lengths)>=2*min(lengths) and B*H>a.cores
 def naive(j):return torch.ops.kda_gpu_port.core(q,k,v,g,beta,pool,idx,cu,64,True,True)
 def amx(C):
  op=torch.ops.kda_flow.balanced if ragged else torch.ops.kda_flow.reference
  return lambda j:op(q,k,v,g,beta,pool,idx,cu,C,7,31)
 calls=dict(naive_A=naive,naive_B=naive,amx_C64=amx(64),amx_C32=amx(32))
 reset();reference=naive(0)[0].clone();reference_state=pool.clone();validation={}
 for label,call in calls.items():
  reset();got=call(0)[0];oe,se=error(got,reference),error(pool,reference_state)
  assert accepted(oe) and accepted(se),(case["name"],label,oe,se)
  validation[label]=dict(output=oe,state=se)
 row=dict(boundary="complete_prefill_KDA",case=case,heads=H,GPU_small_grid=sum((L+63)//64 for L in lengths)*H<=256,amx_scheduler="balanced" if ragged else "reference",validation=validation,**measure(calls,reset,plan["prefill_calls"],"warm"))
 if a.cores==64:
  stages=[]
  for j in range(plan["profile_calls"]):
   reset();t0=time.perf_counter_ns();_,_,stats=torch.ops.kda_gpu_port.forward(q,k,v,g,beta,pool,idx,cu,64,True,True,True);t1=time.perf_counter_ns()
   stages.append(dict(wall_ms=(t1-t0)/1e6,phase_ms=[z*1000 for z in stats.tolist()]))
  row["naive_profile"]=dict(phase_names=plan["phase_names"],samples=stages,scope="Separate observer-instrumented phase diagnosis; not the speedup denominator")
 rows.append(row);record["last_affinity"]=verify(a.cores,cpus);write(out,record)
 print("PREFILL",a.cores,a.rep,case["name"],{name:round(x["median_core_ms"],5) for name,x in row["variants"].items()},flush=True)
 del q,k,v,g,beta,initial,pool,reference,reference_state
batches=plan["selected_by_core"][str(a.cores)]["decode"]
for B in batches:
 q,k,v,g,beta=[trace[name][:B].contiguous() for name in ["q","k","v","g","beta"]];H=q.shape[1]
 idx=torch.arange(B,dtype=torch.int32);cu=torch.arange(B+1,dtype=torch.int32);layers=plan["rotating_state_pools"]
 torch.manual_seed(plan["seed"]);initial=torch.randn(layers,B+1,H,128,128)*.01;pool=initial.clone()
 def reset():pool.copy_(initial)
 def naive(j):return torch.ops.kda_gpu_port.core(q,k,v,g,beta,pool[j%layers],idx,cu,64,True,False)
 def direct(j):return torch.ops.kda_flow.reference(q,k,v,g,beta,pool[j%layers],idx,cu,64,7,31)
 if a.cores==64 and B==1:
  def final(j):return torch.ops.kda_caller_probe_20261110.decode(q,k,v,g,beta,pool[j%layers],idx,cu,8,2)
  policy="SIMD recurrence plus caller8"
 else:final=direct;policy="SIMD recurrence with unchanged model team"
 calls=dict(naive_A=naive,naive_B=naive,amx_C64=direct,amx_final=final)
 reset();reference=torch.stack([naive(j)[0].clone() for j in range(layers)]);reference_state=pool.clone();validation={}
 for label,call in calls.items():
  reset();got=torch.stack([call(j)[0].clone() for j in range(layers)]);oe,se=error(got,reference),error(pool,reference_state)
  assert accepted(oe) and accepted(se),(B,label,oe,se)
  validation[label]=dict(output=oe,state=se)
 row=dict(boundary="complete_decode_KDA",B=B,heads=H,layers=layers,active_state_bytes=layers*B*H*128*128*4,allocated_state_bytes=pool.numel()*pool.element_size(),amx_final_policy=policy,validation=validation,**measure(calls,reset,plan["decode_calls"],"torch_transition"))
 rows.append(row);record["last_affinity"]=verify(a.cores,cpus);write(out,record)
 print("DECODE",a.cores,a.rep,B,{name:round(x["median_core_ms"],6) for name,x in row["variants"].items()},flush=True)
 del q,k,v,g,beta,initial,pool,reference,reference_state
record.update(complete=True,finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());write(out,record)
active.update(complete=True);write(O/"active_worker.json",active)
print("COMPLETE",a.cores,a.rep,len(rows),flush=True)
