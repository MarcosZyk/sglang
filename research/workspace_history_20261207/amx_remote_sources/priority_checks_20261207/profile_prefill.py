"""Exact current S1/S2/S3/Shared replay diagnostics; separate from serving timing."""
from pathlib import Path
import argparse,ctypes,hashlib,json,math,os,random,shutil,statistics,sys,threading,time
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent;ROOT=Path("/workspace")
p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument("--captures",nargs="+");g.add_argument("--capture-root");p.add_argument("--out",required=True);p.add_argument("--reps",type=int,default=15);a=p.parse_args()
if a.capture_root:a.captures=[str(x) for x in sorted(Path(a.capture_root).rglob("prefill.pt"))]
assert a.captures
P=64;domains=[range(8,40),range(48,80),range(88,120)];cpus=[domains[i%3][i//3] for i in range(P)]
os.sched_setaffinity(0,cpus);os.environ.update(OMP_NUM_THREADS=str(P),OMP_THREAD_LIMIT=str(P),OMP_PROC_BIND="true",
 OMP_PLACES=",".join("{"+str(c)+"}" for c in cpus),OMP_WAIT_POLICY="ACTIVE",MKL_NUM_THREADS=str(P))
_numa=ctypes.CDLL("libnuma.so.1")
import torch,sgl_kernel
torch.set_grad_enabled(False);torch.set_num_threads(P);torch.set_num_interop_threads(1)
os.sched_setaffinity(0,cpus);torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str,cpus)))
bind=ctypes.CDLL(str(ROOT/".cache/torch_extensions/kda_paper_clean_20261207/affinity.so"));assert bind.bind_ordered((ctypes.c_int*P)(*cpus),P)==0
sys.path.insert(0,str(ROOT/"research/kda_system/allocator_reuse_20261129/pool_plugin"))
import pool_runtime
pool=pool_runtime.install_allocator()
os.environ["AMX_KDA_AB_CONTROL"]="/tmp/priority_profile_unused"
sys.path.insert(0,str(ROOT/"research/kda_system/gpu_graph_ab_v2_20261201"));import runtime_ab;runtime_ab.load()
for rel in ("kda_head_reuse_20261202/kda_head_reuse_20261202.so","kda_budget_team_20261204/kda_budget_team_20261204.so"):
 torch.ops.load_library(str(ROOT/".cache/torch_extensions"/rel))
frequency=[];stop=threading.Event()
def sample_freq():
 os.sched_setaffinity(0,{118})
 while not stop.is_set():
  values={}
  for c in cpus:
   f=Path(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq")
   if f.exists():values[c]=int(f.read_text())
  frequency.append({"perf_ns":time.perf_counter_ns(),"khz":values})
  stop.wait(.1)
monitor=threading.Thread(target=sample_freq,daemon=True);monitor.start()
from pmu_snapshot import snapshot,difference
from isolation_watch import require_live
isolation_folder=Path(a.out).parent/"isolation"
require_live(isolation_folder)
pmu_socket=Path(a.out).parent/"pmu.sock"
rows=[]
def bitwise(x,y):return torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))
try:
 for path_string in a.captures:
  path=Path(path_string);original=torch.load(path,map_location="cpu",weights_only=False)["args"]
  x,rawg,rawb,ng,cw,cb,al,dt,nw,nb,cs,initial,idx,cu,prefix,lower,eps,decode=original[:18]
  assert not decode and cu.numel()==2 and x.size(0) in (1024,2048,4096,8192,16384,32768)
  T=x.size(0);H=initial.size(1);D=128;C=3*H*D
  # Match graph.cpp convolution_stage and activated gate_stage exactly.
  packed=cw.T.contiguous();bias=cb.float().contiguous() if cb is not None else torch.empty(0,dtype=torch.float32)
  grain=1 if x.T.stride(1)>C and T<=2048 else max(1,T//min(P,64))
  qkv=torch.ops.kda_short_conv_fused_v2.prefill(x.T,packed,bias,cs.clone(),prefix.gt(0),idx,cu,int(grain)).T
  q,k,v=[qkv[:,j*H*D:(j+1)*H*D].view(T,H,D) for j in range(3)]
  gate=rawg.float().reshape(T,H,D).clone();gate.add_(dt.float().reshape(1,H,D))
  factor=al.float().reshape(1,H,1).exp()
  if math.isnan(lower):
   gate.copy_(torch.nn.functional.softplus(gate));gate.mul_(-factor)
  else:gate.mul_(factor).sigmoid_().mul_(lower)
  beta=rawb.float().reshape(T,H).sigmoid().contiguous();gate=gate.contiguous()
  state=initial.clone();pool.reserve(T*H*D*2,2)
  def core_call(name,profile):
   if name in ("S1","S2","Shared"):
    return torch.ops.kda_budget_team.forward(q,k,v,gate,beta,state,idx,cu,4 if name=="Shared" else 1,1 if name=="S1" else 8,profile)
   pv=2 if name in ("S3","T8") else 1;W=1 if name=="S1" else 8;mode=0 if name=="T8" else (1 if W==1 else 2)
   op=torch.ops.kda_head_reuse.profile_prefill if profile else torch.ops.kda_head_reuse.prefill
   result=op(q,k,v,gate,beta,state,idx,cu,32,pv,W,0,mode,0,True)
   return result if profile else (*result,None)
  def call(name,profile):
   pool.activate()
   try:return core_call(name,profile)
   finally:pool.deactivate()
  for name in ("S1","S2","S3","Shared","T8"):
   for _ in range(2):state.copy_(initial);call(name,False)
  schedule=[(name,rep) for rep in range(a.reps) for name in ("S1","S2","S3","Shared","T8")]
  random.Random(20261207+T).shuffle(schedule)
  for name,rep in schedule:
   timings={};reference=None;profile_metrics=None;pmu_record=None
   for instrument in ((False,True) if rep%2==0 else (True,False)):
    require_live(isolation_folder)
    state.copy_(initial)
    pmu_before=snapshot(pmu_socket) if not instrument else None
    begin=time.perf_counter_ns();got=call(name,instrument);finished=time.perf_counter_ns()
    pmu_after=snapshot(pmu_socket) if not instrument else None
    require_live(isolation_folder)
    if not instrument:pmu_record=difference(pmu_before,pmu_after,begin,finished)
    timings[instrument]=(begin,finished)
    if instrument:profile_metrics=got[2]
    if reference is None:reference=(got[0].clone(),state.clone())
    else:assert bitwise(got[0],reference[0]) and bitwise(state,reference[1]),(name,T,"profile correctness")
   start,end=timings[False];ps,pe=timings[True];m=profile_metrics.tolist()
   if name in ("S1","S2","Shared"):
    fields=[{"cpu":int(r[0]),"affinity_count":int(r[1]),"prepare_chunks":int(r[2]),"consume_chunks":int(r[3]),
     "prep_ms":r[8],"consume_ms":r[9],"wait_ms":r[7]*1e-6,"loop_ms":r[10]} for r in m]
   else:
    fields=[{"cpu":int(r[0]),"affinity_count":int(r[8]),"prepare_chunks":int(r[13]),"consume_chunks":int(r[14]),
     "prep_ms":r[4],"consume_ms":r[5],"wait_ms":r[6],"loop_ms":r[7],"prep_cpu_ms":r[10],"consume_cpu_ms":r[11],"wait_cpu_ms":r[12],"prepared_slot_bytes":int(r[15])} for r in m]
   for tid,w in enumerate(fields):
    w["worker_tid"]=tid;w["cpu40_group"]=w["cpu"]//40
    if name in ("S3","T8"):
     w["team"]=int(m[tid][2]);w["rank"]=int(m[tid][3])
     w["team_assignment_evidence"]="Explicit native profile team/rank."
    elif name=="Shared":
     w["team"]=tid//2;w["rank"]=tid%2
     w["team_assignment_evidence"]="Frozen policy4 lane=2*head+rank, task=tid with P64/H32; source-derived using observed tid CPU."
    else:
     w["team"]=tid if w["consume_chunks"] else -1;w["rank"]=0 if w["consume_chunks"] else -1
     w["team_assignment_evidence"]="Policy1 one lane per head, task=tid; source-derived using observed tid CPU."
   assert [r["cpu"] for r in fields]==cpus and all(r["affinity_count"]==1 for r in fields)
   teams={}
   for w in fields:
    if w["consume_chunks"]:teams.setdefault(w["team"],[]).append(w)
   if name in ("S3","Shared","T8"):
    assert len(teams)==H and all(sorted(w["rank"] for w in members)==[0,1] for members in teams.values())
   cross_group_teams=sum(len({w["cpu40_group"] for w in members})>1 for members in teams.values())
   prep_expected=H*T//32*(2 if name=="S3" else 1);consume_expected=H*T//32*(2 if name in ("S3","Shared","T8") else 1)
   assert sum(r["prepare_chunks"] for r in fields)==prep_expected and sum(r["consume_chunks"] for r in fields)==consume_expected
   rows.append({"capture":path_string,"length":T,"variant":name,"rep":rep,"start_ns":start,"end_ns":end,
    "unprofiled_ms":(end-start)/1e6,"profiled_ms":(pe-ps)/1e6,"profile_overhead_ratio":(pe-ps)/(end-start),
    "convolution_grain":grain,"input_strides":{"projected_qkv":list(x.stride()),"Q":list(q.stride()),"K":list(k.stride()),"V":list(v.stride()),"activated_gate":list(gate.stride()),"beta":list(beta.stride())},
    "worker_ms":fields,"cross_cpu40_group_teams":cross_group_teams,"live_teams":len(teams),
    "team_scope":"CPU/40 topology grouping, not OS NUMA or measured cache-hop latency.",
    "pmu_bracket":pmu_record,"profile_bitwise":True,"prep_calls":prep_expected,"consume_calls":consume_expected})
  # All current CPU variants implement the same arithmetic, including shared prep.
  refs=[]
  for name in ("S1","S2","S3","Shared","T8"):
   state.copy_(initial);got=call(name,False);refs.append((got[0].clone(),state.clone()))
  assert all(bitwise(o,refs[0][0]) and bitwise(s,refs[0][1]) for o,s in refs)
  print("PRIORITY_PREFILL_PROFILE_CAPTURE",T,path_string,flush=True)
finally:stop.set();monitor.join()
summary=[]
for T,name in sorted({(r["length"],r["variant"]) for r in rows}):
 rs=[r for r in rows if (r["length"],r["variant"])==(T,name)]
 summary.append({"length":T,"variant":name,"samples":len(rs),"unprofiled_ms":statistics.median(r["unprofiled_ms"] for r in rs),
  "profile_overhead_ratio":statistics.median(r["profile_overhead_ratio"] for r in rs),
  "mean_worker_prep_ms":statistics.median(statistics.mean(w["prep_ms"] for w in r["worker_ms"]) for r in rs),
  "mean_worker_consume_ms":statistics.median(statistics.mean(w["consume_ms"] for w in r["worker_ms"]) for r in rs),
  "mean_worker_wait_ms":statistics.median(statistics.mean(w["wait_ms"] for w in r["worker_ms"]) for r in rs),
  "active_workers":sorted({sum(w["consume_chunks"]>0 for w in r["worker_ms"]) for r in rs}),
  "active_worker_prep_ms":statistics.median(statistics.mean(w["prep_ms"] for w in r["worker_ms"] if w["consume_chunks"]>0) for r in rs),
  "active_worker_consume_ms":statistics.median(statistics.mean(w["consume_ms"] for w in r["worker_ms"] if w["consume_chunks"]>0) for r in rs),
  "active_worker_wait_ms":statistics.median(statistics.mean(w["wait_ms"] for w in r["worker_ms"] if w["consume_chunks"]>0) for r in rs),
  "max_worker_loop_ms":statistics.median(max(w["loop_ms"] for w in r["worker_ms"]) for r in rs)})
result={"complete":True,"diagnostic_only":True,"publication_accepted":False,"cores":P,"rows":rows,"summary":summary,"frequency":frequency,
 "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 "native_receipt":json.loads((HERE.parent/"paper_clean_20261207/build_receipt.json").read_text()),
 "output_allocator":"Same production CPU activation pool, two reusable output slots per length; state reset and comparison clones outside timing.",
 "pool_stats":dict(pool.stats()),"profile_order":"Alternating instrumented/uninstrumented order by repetition.",
 "frequency_scope":"scaling_cur_freq snapshots; not APERF/MPERF residency or a direct thermal-throttling detector.",
 "perf_available":shutil.which("perf") is not None,"timing_scope":"Standalone Layer1 capture replay, states reset outside timing; does not replace serving results.",
 "phase_scope":"Balanced S1/S2 and Shared instrument each window with wall clocks (S1 W1, S2/Shared W8). S3/T8 instrument each chunk with wall and thread CPU clocks. Per-worker sums cannot be added across workers as wall latency."}
Path(a.out).write_text(json.dumps(result,indent=2)+"\n")
print("PRIORITY_PREFILL_PROFILE_COMPLETE",len(rows),flush=True)
