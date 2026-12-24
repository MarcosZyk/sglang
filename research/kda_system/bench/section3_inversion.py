"""Minimal Docker-only Section3 replay: stages, allocated bytes and PMU fallback."""
from pathlib import Path
import argparse, csv, gc, hashlib, json, math, os, resource, statistics, sys, time
assert Path("/.dockerenv").exists(),"Use Docker"
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
P=Path(__file__).resolve().parents[1];HERE=P/"bench"
sys.path.insert(0,str(HERE))
parser=argparse.ArgumentParser()
parser.add_argument("--config",required=True);parser.add_argument("--dest",required=True)
parser.add_argument("--isolation-dir",required=True);parser.add_argument("--child",action="store_true")
args=parser.parse_args();cfg=json.loads(Path(args.config).read_text())
from cpu_plan import plan
from openmp_config import configure,pin
placement=plan(64,"interleaved")
if not args.child:
 env=dict(os.environ);configure(env,placement["worker_cpus"],"iomp")
 env.update(OMP_NUM_THREADS="64",MKL_NUM_THREADS="64",OMP_THREAD_LIMIT="64",
  OMP_MAX_ACTIVE_LEVELS="1",OMP_WAIT_POLICY="ACTIVE",OPENBLAS_NUM_THREADS="1")
 os.execve(sys.executable,[sys.executable,*sys.argv,"--child"],env)
os.sched_setaffinity(0,set(placement["worker_cpus"]))
import torch
torch.set_num_threads(64);torch.set_num_interop_threads(1)
B=P/"build/native";DB=B/"section3_diag"
libraries=[
 B/"kda_paper_gpu_v7_audit/kda_paper_gpu_v7_audit.so",
 DB/"kda_section3_gpu/kda_section3_gpu.so",
 DB/"kda_section3_private/kda_section3_private.so",
 DB/"kda_section3_tools/kda_section3_tools.so",
 B/"kda_short_conv_fused_v2_20261128/kda_short_conv_fused_v2_20261128.so",
 B/"kda_float_env/kda_float_env.so",
]
for lib in libraries:torch.ops.load_library(str(lib))
pin(placement["worker_cpus"],B)
F=torch.ops.kda_float_env;G=torch.ops.kda_paper_gpu_v7;D=torch.ops.kda_section3_gpu
N=torch.ops.kda_prefill_ablation;T=torch.ops.kda_section3_tools;Graph=torch.ops.kda_section3_graph
dest=Path(args.dest);dest.mkdir(parents=True,exist_ok=True)
write=lambda p,v:p.write_text(json.dumps(v,indent=2)+"\n")
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def csvout(name,rows):
 if not rows:return
 with (dest/name).open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def audit():
 rows=F.probe().tolist()
 assert [r[0] for r in rows]==placement["worker_cpus"] and all(r[1]==1 and r[3]==64 and r[2]&0x8040==0x8040 and r[2]&0x6000==0 for r in rows),rows
 return rows
F.set(True);before=audit()
from isolation_watch import require_live
require_live(args.isolation_dir)
def operands(a):
 mixed,raw_gate,raw_beta,_,weight,bias,alog,dtbias=a[:8]
 state=a[11].clone();idx=a[12].clone();cu=a[13].clone();trans=mixed.T
 length=mixed.shape[0];H=state.shape[1]
 grain=1 if trans.stride(1)>mixed.shape[1] and length<=2048 else max(1,length//64)
 bias=torch.empty(0,dtype=torch.float32) if bias is None else bias.float().contiguous()
 qkv=torch.ops.kda_short_conv_fused_v2.prefill(trans,weight.T.contiguous(),bias,
  a[10].clone(),a[14].gt(0),idx,cu,grain).T
 q,k,v=[x.view(length,H,128) for x in qkv.split(H*128,dim=1)]
 gate=raw_gate.float().reshape(length,H,128)
 factor=alog.float().reshape(1,H,1).exp()
 gate.add_(dtbias.float().reshape(1,H,128))
 assert math.isnan(a[15]),"Current Section3 requires canonical non-safe gate"
 torch.ops.aten.softplus.out(gate,1,20,out=gate);gate.mul_(factor.neg_())
 beta=raw_beta.float().reshape(length,H).sigmoid_()
 return [q,k,v,gate,beta,state,idx,cu]
stage_names=["s0_l2norm_q","s1_l2norm_k","s2_prefix_in_core","s3_stage1_diag",
 "s4a_inter_gram","s4b_matrix_inv","s5a_recompute_UZ","s5b_recompute_Kend","s6_stage2_scan","s7_stage3_out",
 "output_zero","other_body"]
def split(clock):
 # CPU-time ratios attribute each unchanged parallel region's measured wall time.
 s4=clock[11]+clock[12];s5=clock[13]+clock[14]
 assert s4>0 and s5>0
 return dict(zip(stage_names,[clock[0],clock[1],clock[2],clock[3],
  clock[4]*clock[11]/s4,clock[4]*clock[12]/s4,
  clock[5]*clock[13]/s5,clock[5]*clock[14]/s5,clock[6],clock[7],clock[8],clock[10]]))
samples=[];summary=[];bytes_rows=[];scratch_rows=[];gates=[];validation=[];memory=[]
pmu={"pmu_available":False,"events":[],"errors":[],"imc_available":False}
fds=[]
try:
 # Standard Linux cache events. No unsupported model-specific raw L2 encoding.
 for name,config in (("LLC_loads",2),("LLC_load_misses",2|(1<<16))):
  row=[]
  for cpu in placement["worker_cpus"]:
   fd=T.pmu_open(3,config,cpu);fds.append(fd);row.append(fd)
  pmu["events"].append({"name":name,"fds":row,"type":3,"config":config})
 pmu["pmu_available"]=True
except RuntimeError as e:
 pmu["errors"].append(str(e).split("\n")[0])
 for fd in fds:os.close(fd)
 fds=[];pmu["events"]=[]
pmu["perf_event_paranoid"]=Path("/proc/sys/kernel/perf_event_paranoid").read_text().strip()
pmu["imc_devices"]=[]
for device in sorted(Path("/sys/bus/event_source/devices").glob("uncore_imc_*")):
 events=device/"events"
 aliases={p.name:p.read_text().strip() for p in events.iterdir()} if events.exists() else {}
 pmu["imc_devices"].append({"device":device.name,"type":(device/"type").read_text().strip(),"aliases":aliases})
pmu["imc_reason"]="No usable exposed cas_count_read/write aliases; no undocumented raw IMC encoding guessed."
pmu["L2_reason"]="No validated model-specific L2 PMU encoding selected."
write(dest/"pmu_memory.json",pmu)
def snap():
 return [[T.pmu_read(fd) for fd in event["fds"]] for event in pmu["events"]]
def diff(a,b):
 result={}
 for event,x,y in zip(pmu["events"],a,b):
  count=0.;running=[]
  for lo,hi in zip(x,y):
   d=[j-i for i,j in zip(lo,hi)];assert d[2]>0
   count+=d[0]*d[1]/d[2];running.append(d[2]/d[1])
  result[event["name"]]=count;result[event["name"]+"_min_running_fraction"]=min(running)
 return result
with torch.inference_mode():
 for length in cfg["lengths"]:
  require_live(args.isolation_dir)
  capture=Path(cfg["capture_paths"][str(length)])
  a=torch.load(capture,weights_only=False)["args"];values=operands(a)
  assert list(values[0].shape)==[length,32,128] and values[6].numel()==1
  source=values[0].as_strided((length,3*32*128),(3*32*128,1),values[0].storage_offset())
  packed=torch.empty_like(source)
  q,k,v=[x.view(length,32,128) for x in packed.split(32*128,dim=1)]
  gate=torch.empty_like(values[3]);beta=torch.empty_like(values[4])
  original_prefix=values[3].clone().view(-1,64,32,128)
  for i in range(1,64):original_prefix[:,i].add_(original_prefix[:,i-1])
  original_prefix=original_prefix.reshape(length,32,128);prefix=torch.empty_like(original_prefix)
  initial=values[5];state=torch.empty_like(initial);output=torch.empty((length,32,128),dtype=torch.bfloat16)
  def refresh():
   packed.copy_(source);gate.copy_(values[3]);beta.copy_(values[4]);prefix.copy_(original_prefix);state.copy_(initial)
  def run(name):
   if name in ("G","diag"):
    return (G if name=="G" else D).run_out(q,k,v,prefix,beta,state,values[6],values[7],output,64,False)[2]
   return (N.run_value_out if name=="V" else N.run_out)(q,k,v,gate,beta,state,values[6],values[7],output,
     64 if name=="N" else 32,1 if name=="N" else 8,4 if name=="N" else 3)[2]
  # Warm/validate outside all clocks. Scratch template instances stay endpoint-specific.
  validated={}
  for name in ("G","diag","N","A","V"):
   for _ in range(2):refresh();run(name)
   validated[name]=(output.clone(),state.clone())
  bitwise=lambda x,y:torch.equal(x.view(torch.uint8),y.view(torch.uint8))
  assert all(bitwise(x,y) for x,y in zip(validated["G"],validated["diag"]))
  cross=[]
  for name in ("N","A","V"):
   for x,y in zip(validated[name],validated["G"]):
    delta=x.float()-y.float();nrms=float(delta.square().mean().sqrt()/y.float().square().mean().sqrt().clamp_min(1e-30))
    assert bool(torch.isfinite(x).all()) and nrms<=.02,(name,nrms)
    cross.append({"variant":name,"nrms":nrms})
  assert all(bitwise(x,y) for x,y in zip(validated["A"],validated["V"]))
  # Read actual capacities, not the earlier audit formula.
  scratch={}
  for name in ("N","A","V"):
   audit_op=N.audit_value_out if name=="V" else N.audit_out
   refresh();rows=audit_op(q,k,v,gate,beta,state,values[6],values[7],output,
     64 if name=="N" else 32,1 if name=="N" else 8,4 if name=="N" else 3).tolist()
   assert [r[0] for r in rows]==placement["worker_cpus"] and all(r[1]==1 for r in rows)
   assert sum(r[2] for r in rows)==(64 if name=="V" else 32)
   capacities=N.scratch_audit(64 if name=="N" else 32,name=="V").tolist()
   active=[r for r,j in zip(capacities,rows) if j[2]]
   assert len(active)==(64 if name=="V" else 32) and len({tuple(x) for x in active})==1
   data_bytes=sum(active[0][:4]);total=sum(sum(x) for x in active)
   scratch[name]={"active_workers":len(active),"per_worker_data_bytes":data_bytes,
     "prepared_bytes":active[0][0],"prep_bytes":active[0][1],"row_bytes":active[0][2],
     "reference_bytes":active[0][3],"per_worker_object_bytes":active[0][4],
     "total_data_bytes":data_bytes*len(active),"total_bytes_including_objects":total,
     "worker_allocations":capacities,"worker_affinity":rows}
  scratch_rows.append({"length":length,"variants":scratch})
  work=D.work_bytes();names=["qn","kn","U","Z","Kend","delta","F","inv","diag","snap","owned_prefix"]
  allocations={name:{"constructed_bytes":work[2*i],"capacity_bytes":work[2*i+1]} for i,name in enumerate(names)}
  actual=sum(x["constructed_bytes"] for x in allocations.values())
  assert actual==D.initialized_bytes()==int(74*length/1024*(1<<20)),(length,actual,D.initialized_bytes())
  bytes_rows.append({"length":length,"Work":allocations,"work_constructed_bytes":actual,
   "work_capacity_bytes":sum(x["capacity_bytes"] for x in allocations.values()),
   "initialized_bytes_cumulative":D.initialized_bytes(),"external_prefix_bytes":prefix.numel()*4,
   "scratch":{n:{k:v for k,v in x.items() if k not in ("worker_allocations","worker_affinity")} for n,x in scratch.items()}})
  growth=(G.growth(),G.initialized_bytes(),D.growth(),D.initialized_bytes(),N.growth())
  def check(name):
   assert (G.growth(),G.initialized_bytes(),D.growth(),D.initialized_bytes(),N.growth())==growth
   assert all(bitwise(x,y) for x,y in zip((output,state),validated[name]))
  if length!=2048:
   local=[];pairs=[]
   for rep in range(3):
    times=[]
    for role,name in (("A1","G"),("C","diag"),("A2","G")):
     refresh();ms=run(name);clock=D.stage_clocks() if name=="diag" else None
     check(name)
     row={"length":length,"round":rep,"role":role,"variant":name,"cpp_ms":ms,"raw_clocks_seconds":clock}
     if clock:
      stages={k:v*1000 for k,v in split(clock).items()}
      assert abs(sum(stages.values())-ms)<1e-5
      row["stages_ms"]=stages
     local.append(row);samples.append(row);times.append(ms)
    base=(times[0]+times[2])/2
    pairs.append({"round":rep,"base_ms":base,"diag_ms":times[1],"overhead_pct":100*(times[1]/base-1),
      "aa_pct":100*abs(times[0]-times[2])/base})
   # Select actual median-total diagnostic sample so attribution adds exactly.
   representative=sorted([r for r in local if r["variant"]=="diag"],key=lambda r:r["cpp_ms"])[1]
   stages=representative["stages_ms"];total=representative["cpp_ms"]
   tax=stages["s4b_matrix_inv"]+stages["s5a_recompute_UZ"]
   useful=sum(stages[n] for n in ("s0_l2norm_q","s1_l2norm_k","s3_stage1_diag","s4a_inter_gram","s5b_recompute_Kend"))
   scanout=stages["s6_stage2_scan"]+stages["s7_stage3_out"]
   median_offset=100*(statistics.median(r["cpp_ms"] for r in local if r["variant"]=="diag")/
    statistics.median(r["cpp_ms"] for r in local if r["variant"]=="G")-1)
   result={"length":length,"G_median_ms":statistics.median(r["cpp_ms"] for r in local if r["variant"]=="G"),
    "diag_median_ms":total,"diag_median_offset_pct":median_offset,
    "paired_diag_overhead_median_pct":statistics.median(p["overhead_pct"] for p in pairs),
    "instrumentation_accepted":abs(median_offset)<3,"aa_max_pct":max(p["aa_pct"] for p in pairs),
    **{k+"_ms":v for k,v in stages.items()},"compute_tax_ms":tax,"compute_tax_pct":100*tax/total,
    "useful_stage1_ms":useful,"stage1_tax_ratio":(useful+tax)/useful,
    "stage2_plus_stage3_ms":scanout,"stage2_plus_stage3_pct":100*scanout/total,
    **{k+"_us_per_token":v*1000/length for k,v in stages.items()},
    "pairs":pairs,"representative_round":representative["round"]}
   summary.append(result);print("SECTION3_STAGES",json.dumps({k:v for k,v in result.items() if k in ("length","G_median_ms","diag_median_offset_pct","compute_tax_pct","stage1_tax_ratio","stage2_plus_stage3_pct","instrumentation_accepted")}),flush=True)
   # Separate short PMU windows, or required G/N slope fallback. Fixed inputs, 3 samples; no matrix study.
   variants=("G","N","V") if pmu["pmu_available"] and length<=16384 else ("N",)
   for name in variants:
    for rep in range(3):
     refresh();lo=snap();ms=run(name);hi=snap();check(name)
     memory.append({"length":length,"variant":name,"round":rep,"cpp_ms":ms,
       "us_per_token":ms*1000/length,"R":1,"same_fixed_inputs":True,**diff(lo,hi)})
  validation.append({"length":length,"capture":str(capture),"capture_sha256":sha(capture),
   "G_diag_bitwise_output_and_state":True,"A_V_bitwise":True,"cross_algorithm":cross,
   "workspace_growth_main":0,"prepared_prefix":True})
  # Measure exact canonical upstream gate on/off, outside recurrence.
  Graph.reserve_forward_workspace(a[1],length,32)
  for prefix_flag in (False,True):T.gate(a[1],a[2],a[6],a[7],values[7],a[15],prefix_flag)
  graph_growth=Graph.growth()
  if length!=2048:
   for rep in range(3):
    times=[]
    for role,prefix_flag in (("A1",False),("C",True),("A2",False)):
     _,_,ms=T.gate(a[1],a[2],a[6],a[7],values[7],a[15],prefix_flag);times.append(ms)
     assert Graph.growth()==graph_growth
    gates.append({"length":length,"round":rep,"off_a1_ms":times[0],"on_ms":times[1],"off_a2_ms":times[2],
     "prefix_increment_ms":times[1]-(times[0]+times[2])/2})
  write(dest/"stage_breakdown.json",{"summary":summary,"samples":samples})
  write(dest/"vmat_audit.json",bytes_rows);write(dest/"scratch_audit.json",scratch_rows)
  write(dest/"functional.json",validation);write(dest/"prefix_external.json",gates)
  csvout("stage_breakdown.csv",[{k:v for k,v in r.items() if k!="pairs"} for r in summary])
  write(dest/"memory_samples.json",memory);csvout("pmu_memory.csv",memory)
  # Let huge captured storages die before the next length, keeping persistent native buffers.
  del a,values,source,packed,q,k,v,gate,beta,original_prefix,prefix,initial,state,output,validated,refresh,run,check
  gc.collect()
 # Optional brief sustained bandwidth run, all arrays far beyond LLC.
 n=1<<27
 a=torch.empty(n,dtype=torch.float64);b=torch.empty_like(a);c=torch.empty_like(a)
 a.fill_(0);b.fill_(1);c.fill_(2);T.stream(a,b,c,2)
 stream_times=T.stream(a,b,c,10);assert bool((a==7).all())
 logical=n*24
 write(dest/"stream_bandwidth.json",{"cores":64,"elements_per_array":n,"dtype":"FP64",
  "array_bytes":n*8,"working_set_bytes":n*24,"warm_calls":2,"main_calls":10,
  "times_ms":stream_times,"logical_bytes_per_call":logical,
  "logical_GB_s_median":statistics.median(logical/ms/1e6 for ms in stream_times),
  "logical_GB_s_max":max(logical/ms/1e6 for ms in stream_times),
  "stores":"ordinary temporal; logical bandwidth excludes RFO/writeback overhead",
  "correct":True,"scope":"STREAM-style compiled OpenMP Triad, not the upstream STREAM executable"})
 del a,b,c
after=audit();require_live(args.isolation_dir)
for fd in fds:os.close(fd)
write(dest/"provenance.json",{"complete":True,"source_commit":cfg["source_commit"],"cpu_plan":placement,
 "mxcsr_before":before,"mxcsr_after":after,"FTZ_DAZ_RNE":True,"model_loads":0,
 "build_manifest":json.loads((DB/"manifest.json").read_text()),
 "binary_sha256":{str(x):sha(x) for x in libraries},
 "runner_sha256":sha(__file__),"config":cfg,"main_stage_calls":len(samples),
 "sampling":"3 A/C/A per length, no extra barriers; no discarded samples/reloads",
 "timer":"C++ run_out, validation/output.zero/real dispatch included; common upstream conv/gate/prefix and state/input reset excluded",
 "cache_policy":"same-input replay; overwrite QKV/gate/beta/prefix outside every call, persistent warm scratch; no artificial cold_all",
 "attribution":"Each s4/s5 original parallel wall interval apportioned using summed worker CLOCK_THREAD_CPUTIME_ID; setup/teardown cost proportionally included, not independently measured substage wall clocks",
 "stage_representative":"actual median-total diagnostic sample; its components sum exactly",
 "instrumentation_all_accepted":all(r["instrumentation_accepted"] for r in summary),
 "workspace_growth_main":0,"start_end_unix":[cfg["created_unix"],time.time()]})
print("SECTION3_REPLAY_COMPLETE",flush=True)
