"""Exact 16K core operands: work counts and ordinary-call CPU occupancy. Docker only."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,os,random,sys,time
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
OLD=ROOT/"research/kda_system/core_scaling_20261204"
p=argparse.ArgumentParser();p.add_argument("--cores",type=int,choices=(32,48,64,80),required=True);p.add_argument("--rep",type=int,required=True);args=p.parse_args();n=args.cores
sys.path.insert(0,str(ROOT/"research/kda_system"))
from balanced_affinity import cpus_for
requested=sorted(cpus_for(n));os.sched_setaffinity(0,requested)
assert os.environ["OMP_PLACES"]==",".join("{"+str(c)+"}" for c in requested)
assert os.environ["OMP_PROC_BIND"]=="true" and int(os.environ["OMP_THREAD_LIMIT"])==n
import torch
torch.set_num_threads(n);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
sys.path.insert(0,str(OLD))
import core_binding
workers=core_binding.inspect_static(n)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((OLD/"frozen_inputs/manifest.json").read_text());loaded={}
for rel in (
 ".cache/torch_extensions/kda_short_conv_20261127/kda_short_conv_20261127.so",
 ".cache/torch_extensions/kda_short_conv_fused_v2_20261128/kda_short_conv_fused_v2_20261128.so",
 ".cache/torch_extensions/kda_gpu_port_v7_20261201/kda_gpu_port_v7.so",
 ".cache/torch_extensions/kda_cache_vecnorm_20261201/kda_cache_vecnorm.so",
 ".cache/torch_extensions/kda_head_reuse_20261202/kda_head_reuse_20261202.so",
 ".cache/torch_extensions/kda_paper_prefill_20261203/kda_paper_prefill_20261203.so"):
 assert sha(ROOT/rel)==manifest[rel]
 torch.ops.load_library(str(ROOT/rel));loaded[rel]=manifest[rel]
build=ROOT/".cache/experiment_build/core_worker_audit_20261204"
receipt=json.loads((build/"receipt.json").read_text())
assert sha(build/"kda_worker_inputs_20261204.so")==receipt["binaries"]["kda_worker_inputs_20261204.so"]
torch.ops.load_library(str(build/"kda_worker_inputs_20261204.so"))
capture=ROOT/"reports/kda_system/core_scaling_20261204/captures/L16384.pt"
numeric=json.loads((ROOT/"reports/kda_system/core_scaling_20261204/numerical_validation.json").read_text())
assert sha(capture)==numeric["capture_sha256"]
raw=torch.load(capture,map_location="cpu",weights_only=False)["args"]
T=raw[0].size(0);H=raw[11].size(1);assert (T,H)==(16384,32) and not raw[17]
helper=torch.ops.kda_worker_inputs;graph=torch.ops.kda_paper_prefill
head=torch.ops.kda_head_reuse
def fresh():
 v=list(raw);v[10]=v[10].clone();v[11]=v[11].clone();return v
def direct(vals,variant,profile=False):
 if variant=="S3":
  return (head.profile_prefill if profile else head.prefill)(*vals,32,2,8,0,2,0,True)
 assert not profile
 return torch.ops.kda_gpu_port_v7.core_prefill_prefix(*vals,64,True,not __import__("math").isnan(raw[15]),False)
inputs={};initial={};validation={}
for name,variant in (("G",0),("S3",3)):
 v=fresh();graph.reserve_forward_workspace(v[0],T,H)
 ref,times=graph.forward(*v,variant,False);ref=ref.clone();refstate=v[11].clone();refconv=v[10].clone()
 values=fresh();operand=list(helper.prepare(*values,name=="G"));initial[name]=operand[5].clone()
 out=direct(operand,name)[0]
 finish=helper.finish(out,raw[3],raw[8],raw[9],raw[16])
 assert torch.equal(ref,finish) and torch.equal(refstate,operand[5]) and torch.equal(refconv,values[10])
 validation[name]={"graph_output_bitwise":True,"state_bitwise":True,"conv_state_bitwise":True,
  "operand_strides":[list(x.stride()) for x in operand[:5]]}
 inputs[name]=operand
 del ref,refstate,refconv,out,finish
check_values=inputs["S3"][:5]+[initial["S3"].clone()]+inputs["S3"][6:]
# Install the same frozen pool only after the captured operands are owned.
poolpath=ROOT/".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so"
assert sha(poolpath)==manifest[str(poolpath.relative_to(ROOT))]
spec=importlib.util.spec_from_file_location("cpu_activation_pool_20261129",poolpath)
pool=importlib.util.module_from_spec(spec);spec.loader.exec_module(pool)
assert pool.install(1<<20,8<<30);assert pool.reserve(T*H*128*2,4);pool.activate()
def reset(name):inputs[name][5].copy_(initial[name])
for name in inputs:
 for _ in range(4):reset(name);out=direct(inputs[name],name)[0];del out
pool_before=dict(pool.stats());growth_before=int(head.scratch_growth_count())
def snapshot():
 rows={}
 for entry in Path("/proc/self/task").iterdir():
  try:
   runtime,wait,slices=map(int,(entry/"schedstat").read_text().split())
   cpus=os.sched_getaffinity(int(entry.name))
   rows[int(entry.name)]=(runtime,wait,slices,list(cpus))
  except (FileNotFoundError,ProcessLookupError):pass
 return rows
ordinary=[];profiles=[]
for rep in range(3):
 for name in ("G","S3","G"):
  reset(name);before=snapshot();c0=time.process_time_ns();t0=time.perf_counter_ns()
  result=direct(inputs[name],name)
  wall=time.perf_counter_ns()-t0;cpu=time.process_time_ns()-c0;after=snapshot()
  rows=[]
  for tid in sorted(before.keys()&after.keys()):
   b,a=before[tid],after[tid]
   rows.append({"tid":tid,"affinity":a[3],"runtime_ms":(a[0]-b[0])/1e6,"runqueue_wait_ms":(a[1]-b[1])/1e6})
  ordinary.append({"round":rep,"variant":name,"wall_ms":wall/1e6,"process_cpu_ms":cpu/1e6,
   "scheduled_busy_cores":cpu/wall,"threads":rows})
  del result
 reset("S3");result=direct(inputs["S3"],"S3",True);out,state,metrics=result
 check_values[5].copy_(initial["S3"]);check=direct(check_values,"S3")
 assert torch.equal(out,check[0]) and torch.equal(state,check[1])
 del check
 assert metrics.shape==(n,16)
 rows=metrics.tolist();calls=[int(r[14]) for r in rows];expected=sorted([1024]*32 if n==32 else ([1024]*16+[512]*32 if n==48 else ([512]*64 if n==64 else [512]*64+[0]*16)))
 assert sorted(calls)==expected and sum(calls)==32768 and all(r[13]==r[14] and r[8]==1 for r in rows)
 assert sorted(int(r[0]) for r in rows)==requested
 profiles.append({"round":rep,"rows":rows,"consume_call_histogram":{str(c):calls.count(c) for c in sorted(set(calls))},
  "brgemm_calls_derived_from_consume":sum(calls)*3,"amx_calling_workers":sum(c>0 for c in calls),
  "phase_cpu_ms":sum(r[10]+r[11] for r in rows),"max_worker_loop_ms":max(r[7] for r in rows)})
 del result,out,state,metrics
assert int(head.scratch_growth_count())==growth_before
assert pool.stats()["misses"]==pool_before["misses"]
pool_after=dict(pool.stats());pool.deactivate()
dest=ROOT/"reports/kda_system/core_worker_audit_20261204";dest.mkdir(exist_ok=True)
record={"complete":True,"cores":n,"rep":args.rep,"workers":workers,"validation":validation,
 "capture_sha256":sha(capture),"native_sha256":loaded,"build_receipt":receipt,
 "ordinary":ordinary,"profiles":profiles,"profile_columns":["cpu","domain","team","rank","prepare_wall_ms","consume_wall_ms","explicit_team_wait_ms","worker_loop_wall_ms","affinity_count","worker_loop_cpu_ms","prepare_cpu_ms","consume_cpu_ms","explicit_team_wait_cpu_ms","prepare_calls","consume_calls","prepared_bytes"],
 "zero_workspace_growth":True,"zero_pool_misses":True,"pool_before":pool_before,"pool_after":pool_after,
 "scope":"Core-only replay of exact captured graph operands. CPU time includes waits/spin/cache stalls; profile clocks add overhead. Counts, not AMX peak utilization."}
(dest/f"c{n}_rep{args.rep}.json").write_text(json.dumps(record,indent=2)+"\n")
print("WORKER_AUDIT_COMPLETE",n,args.rep,profiles[0]["amx_calling_workers"],profiles[0]["consume_call_histogram"],flush=True)
