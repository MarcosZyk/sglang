"""Pure Python client; server owns all Torch/OpenMP workers. Docker only."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,random,signal,statistics,subprocess,sys,time,urllib.request,importlib.util
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent;PACKAGE=HERE.parent
sys.path.insert(0,str(HERE))
p=argparse.ArgumentParser();p.add_argument("--config",required=True);p.add_argument("--isolation-dir",required=True)
p.add_argument("--dest",required=True);p.add_argument("--warm-only",action="store_true")
args=p.parse_args();args.load=0
CFG=json.loads(Path(args.config).read_text());P=CFG["cores"]
for key in ("question","time_budget_seconds","stop_when"):
 assert CFG.get(key),("missing experiment scope",key)
assert CFG.get("jobs"),"Explicit minimal jobs required"
assert float(CFG["time_budget_seconds"])>0,"Time budget must be positive"
assert P in (32,48,64,80),"Supported physical core counts: 32,48,64,80"
assert not any(k in CFG for k in ("loads","blocks","start_load","replicate_blocks")),"One process per configuration"
diagnostic=any(CFG.get(k) for k in ("decode_diagnostics","decode_cost_diagnostics","decode_design_diagnostics"))
CFG.setdefault("decode_cpp_clock",not diagnostic)
CFG.setdefault("fixed_prefill","V" if CFG.get("prefill_flow") else "S3")
CFG.setdefault("float_env_policy","ftz_daz")
assert CFG["float_env_policy"]=="ftz_daz"
has_decode=any(job["kind"]=="decode" for job in CFG["jobs"])
CFG.setdefault("decode_cache_policy","cold_all" if has_decode else "none")
assert not has_decode or CFG["decode_cache_policy"]=="cold_all","Decode performance requires per-call cold data"
if has_decode:
 from decode_cache import build as build_cache_control
 build_cache_control()
assert not (CFG["decode_cpp_clock"] and diagnostic),"Production C++ clocks cannot use a diagnostic replacement operator"
assert not CFG.get("decode_layer_clock") or (has_decode and CFG["decode_cpp_clock"] and not diagnostic)
for job in CFG["jobs"]:
 assert job["kind"] in ("prefill","decode") and len(job["contrast"])==2
 allowed=({"G","N","A","V","L"} if CFG.get("prefill_flow") else {"G","S1","S2","S3","S64","Shared"}) if job["kind"]=="prefill" else {"Base","FuseRow1"}
 if job["kind"]=="decode" and CFG.get("decode_cost_diagnostics"):allowed.add("FuseRow1GuardedBmm")
 if job["kind"]=="decode" and CFG.get("decode_design_diagnostics"):allowed.update(("HeadStaged","FuseTile","BaseTimed","FuseTimed"))
 if CFG.get("float_env_diagnostics"):allowed.update(("L0","L1","G0","G1","V0","V1"))
 assert all(name in allowed for name in job["contrast"]),("unsupported variant",job["contrast"])
 assert job.get("pairs",CFG.get("pairs",3))>0
 assert job.get("samples_per_arm",CFG.get("samples_per_arm",1))>0
 if job.get("pairs",CFG.get("pairs",3))>3 or job.get("samples_per_arm",CFG.get("samples_per_arm",1))>1:
  assert CFG.get("sampling_reason"),"Extra sampling needs a concrete reason"
 if job["kind"]=="decode":assert job.get("length",128)==128 and job.get("batch",1) in (1,2,4,8,16)
print("EXPERIMENT_SCOPE",CFG["question"],"budget_seconds",CFG["time_budget_seconds"],"stop_when",CFG["stop_when"],flush=True)
from cpu_plan import plan as cpu_plan
PLACEMENT=cpu_plan(P,CFG.get("worker_order","clustered"));cpus=PLACEMENT["worker_cpus"]
assert os.environ.get("AMX_BENCH_WORKER_ORDER",PLACEMENT["worker_order"])==PLACEMENT["worker_order"]
CLIENT_CPU=PLACEMENT["client_cpu"]
os.sched_setaffinity(0,{CLIENT_CPU})
DEST=Path(args.dest)/("load"+str(args.load));DEST.mkdir(parents=True,exist_ok=False)
CONTROL=DEST/"control.json";TRACE=DEST/"layer_trace.jsonl";MTRACE=DEST/"model_trace.jsonl"
LOG=DEST/"server.log";STATUS=DEST/"status.json";RAW=DEST/"raw_samples.jsonl"
BASE="http://127.0.0.1:30000";server=None;thread_sampler=None
PLAN=json.loads((PACKAGE/"inputs/serving_plan.json").read_text())
INPUTS=json.loads((PACKAGE/"inputs/prefill_ids.json").read_text())
NATURAL=json.loads((PACKAGE/"inputs/natural_ids.json").read_text())
PROMPTS=json.loads((PACKAGE/"inputs/prompts_b16.json").read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,separators=(",",":")).encode()).hexdigest()
def host_check():
 return {"unix":time.time(),"loadavg":Path("/proc/loadavg").read_text().strip(),
  "uptime":Path("/proc/uptime").read_text().strip(),"scope":"host kernel loadavg/uptime, read inside Docker"}
def write(p,v):
 tmp=p.with_suffix(p.suffix+".tmp");tmp.write_text(json.dumps(v,indent=2)+"\n");os.replace(tmp,p)
def get(path):
 with urllib.request.urlopen(BASE+path,timeout=5) as r:return json.load(r)
def set_control(c):write(CONTROL,c)
def tail(path,offset):
 with path.open() as f:f.seek(offset);return [json.loads(s) for s in f if s.strip()]
status={"complete":False,"main_executed":not args.warm_only,"load":args.load,"config":CFG,"runner_sha256":sha(Path(__file__)),"source_sha256":{x:sha(PACKAGE/x) for x in ("bench/run_once.py","bench/service_affinity.py","runtime/serving.py","runtime/moe.py","bench/ipc_cleanup.py","runtime/plugin/sitecustomize.py")},
 "config_sha256":sha(args.config),"model_revision":PLAN["model_revision"],"pairs":[],"warmups":[],
 "image_digest":"sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503",
 "native_receipt":json.loads((PACKAGE/"build/native/manifest.json").read_text()),"input_provenance":json.loads((PACKAGE/"inputs/provenance.json").read_text()),
 "input_sha256":{},"output_sha256":{},"started_unix":time.time(),"host_before":host_check()}
status["source_sha256"]["bench/openmp_config.py"]=sha(HERE/"openmp_config.py")
status["source_sha256"]["bench/cpu_plan.py"]=sha(HERE/"cpu_plan.py")
status["source_sha256"]["bench/isolation_watch.py"]=sha(HERE/"isolation_watch.py")
status["cpu_plan"]=PLACEMENT
if CFG.get("prefill_flow"):
 status["prefill_flow_binary_sha256"]={name:sha(PACKAGE/"build/native"/CFG[key]/(name+".so")) for key,name in
  (("prefill_binary_directory","kda_head_reuse_20261202"),("graph_binary_directory","kda_paper_balanced_20261207"))}
 status["prefill_G_binary_sha256"]=sha(PACKAGE/"build/native/kda_paper_gpu_v7_audit/kda_paper_gpu_v7_audit.so")
 status["prefill_node_policy"]={"G":[64,None,None],"N":[64,1,4],"A":[32,8,3],"V":[32,8,3]}
 status["prefill_kernel_clock"]="C++ run_out body; layer/model include ordinary upstream/downstream work"
if CFG.get("llama_prefill"):
 status["llama_build"]=json.loads((PACKAGE/"build/native/llama_cpp/stack_manifest.json").read_text())
 status["source_sha256"]["native/llama_cpp.cpp"]=sha(PACKAGE/"native/llama_cpp.cpp")
 status["source_sha256"]["native/graph.cpp"]=sha(PACKAGE/"native/graph.cpp")
status["float_env_policy"]=CFG["float_env_policy"]
status["source_sha256"]["runtime/float_env.py"]=sha(PACKAGE/"runtime/float_env.py")
status["source_sha256"]["native/float_env.cpp"]=sha(PACKAGE/"native/float_env.cpp")
status["float_env_binary_sha256"]=sha(PACKAGE/"build/native"/CFG.get("float_env_binary_directory","kda_float_env")/"kda_float_env.so")
status["source_sha256"]["bench/decode_cache.py"]=sha(HERE/"decode_cache.py")
status["source_sha256"]["runtime/decode.py"]=sha(PACKAGE/"runtime/decode.py")
status["source_sha256"]["runtime/decode_projection.py"]=sha(PACKAGE/"runtime/decode_projection.py")
if CFG.get("decode_layer_clock"):status["source_sha256"]["bench/layer_clock.py"]=sha(HERE/"layer_clock.py")
if has_decode:status["decode_cache_control"]=json.loads((PACKAGE/"build/native/decode_workload_controls/manifest.json").read_text())
status["openmp_runtime"]=CFG.get("openmp_runtime","gomp")
if status["openmp_runtime"]=="iomp":status["openmp_library_sha256"]=sha("/opt/.venv/lib/libiomp5.so")
expected={};sample_count=0;captured_geometry=set()
for path in (TRACE,MTRACE,RAW):path.write_text("")
set_control({"variant":"Base","prefill_variant":CFG.get("fixed_prefill","S3"),
 "case":"startup","phase":"startup","arm":"startup","sample":"startup"})
import fcntl
lock=Path("/dev/shm/amx-kda-bench.lock").open("a")
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
from isolation_watch import IsolationWatch
watch=IsolationWatch(args.isolation_dir,DEST/"isolation_failure_observed.json",cpu=PLACEMENT["sampler_cpu"])
deadline_run=time.monotonic()+float(CFG["time_budget_seconds"])
def interrupted(signum,frame):raise KeyboardInterrupt("Experiment stopped")
for signum in (signal.SIGTERM,signal.SIGINT):signal.signal(signum,interrupted)
def check():
 watch.check()
 if time.monotonic()>deadline_run:raise TimeoutError("Experiment time budget exhausted")
def generate(job,name,phase,arm,detail=False,capture=False):
 global sample_count
 check()
 sample_count+=1
 sample=f"l{args.load}_s{sample_count}"
 L=int(job.get("length",128));B=int(job.get("batch",1));decode=job["kind"]=="decode"
 ids=[x["input_ids"] for x in PROMPTS[:B]] if decode else [(NATURAL if job.get("natural") else INPUTS)[str(L)]]
 key=job["id"];status["input_sha256"][key]=digest(ids)
 tokens=64 if decode else 1
 c={"variant":name,"case":key,"phase":phase,"arm":arm,"sample":sample,"detail":detail,
 "storage_audit":phase=="warmup" and bool(CFG.get("storage_audit")),
 "float_env_enabled":name.endswith("1") if CFG.get("float_env_diagnostics") else True,
 "capture":capture,"prefill_variant":job.get("prefill_variant",CFG.get("fixed_prefill","S3")) if decode else name}
 if CFG.get("float_env_capture") and name=="L0" and phase=="warmup" and arm.endswith("_1"):
  previous=[json.loads(x) for x in MTRACE.read_text().splitlines() if x.strip()]
  prior=previous[-1]["all_prefill_cpp_ms"]
  c.update(diagnostic_capture_ordinals=sorted({1,max(range(20),key=lambda i:prior[i])}),
      diagnostic_capture_dir=str(DEST/"float_captures"))
 set_control(c);lo=TRACE.stat().st_size;mo=MTRACE.stat().st_size
 rids=[f"clean_{sample}_{i}" for i in range(B)]
 body={"rid":rids,"input_ids":ids,"sampling_params":{"max_new_tokens":tokens,"temperature":0,"ignore_eos":True},"stream":True}
 req=urllib.request.Request(BASE+"/generate",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
 started=time.perf_counter_ns();first={};completed={};events={}
 with urllib.request.urlopen(req,timeout=min(1800,max(1,deadline_run-time.monotonic()))) as response:
  for raw in response:
   check()
   if not raw.startswith(b"data:"):continue
   data=raw[5:].strip()
   if data==b"[DONE]":break
   event=json.loads(data)
   if "error" in event:raise RuntimeError(str(event["error"]))
   rid=event["meta_info"]["id"]
   if event.get("output_ids"):
    event_ns=time.perf_counter_ns();first.setdefault(rid,event_ns);events[rid]=event
    if len(event["output_ids"])==tokens:completed[rid]=event_ns
 finished=time.perf_counter_ns()
 assert set(events)==set(completed)==set(rids),(events,completed,rids)
 outputs=[]
 for rid in rids:
  e=events[rid];info=e["meta_info"]
  assert info["prompt_tokens"]==L and info["completion_tokens"]==tokens and info.get("cached_tokens",0)==0,info
  assert len(e["output_ids"])==tokens,e
  outputs.append(e["output_ids"])
 outsha=digest(outputs)
 parity_key=("prefill_"+str(L)+"_b"+str(B)+"_"+str(bool(job.get("natural")))) if CFG.get("prefill_flow") else key
 if parity_key in expected:assert expected[parity_key]==outputs,("TOKEN_PARITY_FAILURE",parity_key,name,expected[parity_key],outputs)
 else:expected[parity_key]=outputs
 status["output_sha256"][key]=outsha
 layers=tail(TRACE,lo);models=tail(MTRACE,mo)
 assert len(layers)==len(models)==(64 if decode else 1),(key,len(layers),len(models))
 assert all(x["control"]["sample"]==sample for x in layers+models)
 assert all(m["kda_calls"]==20 and m["workers"]["worker_cpus"]==cpus for m in models)
 if decode:
  assert [x["mode"] for x in layers]==["EXTEND"]+["DECODE"]*63
  assert layers[0]["tokens"]==128*B and layers[0]["batch_size"]==B and layers[0]["prefix_lens"]==[0]*B,layers[0]
  assert all(x["tokens"]==x["batch_size"]==B for x in layers[1:]),[(x["tokens"],x["batch_size"]) for x in layers]
  metric={"decode_operator_ms":statistics.mean(x["operator_ms"] for x in layers[1:]),
   "layer1_ms":statistics.mean(x["layer_ms"] for x in layers[1:])}
  if CFG["decode_cpp_clock"]:
   assert all(0<x["decode_cpp_kernel_ms"]<=x["operator_ms"] for x in layers[1:])
   metric["decode_cpp_kernel_ms"]=statistics.mean(x["decode_cpp_kernel_ms"] for x in layers[1:])
  if CFG.get("decode_layer_clock"):
   assert all(x["cache_excluded_calls"]==1 and
    0<x["decode_cpp_kernel_ms"]<=x["operator_cache_excluded_ms"]<=x["layer_cache_excluded_ms"] for x in layers[1:])
   metric["layer1_cache_excluded_ms"]=statistics.mean(x["layer_cache_excluded_ms"] for x in layers[1:])
   metric["decode_operator_cache_excluded_ms"]=statistics.mean(x["operator_cache_excluded_ms"] for x in layers[1:])
 else:
  l,m=layers[0],models[0]
  assert l["mode"]==m["mode"]=="EXTEND" and l["tokens"]==L and l["batch_size"]==B==1 and l["prefix_lens"]==[0],l
  metric={"prefill_kernel_ms":l["prefill_cpp_kernel_ms"] if CFG.get("prefill_flow") else l["operator_phase_ms"]["recurrence"],"layer1_ms":l["layer_ms"],
   "model_forward_ms":m["model_ms"],"ttft_ms":statistics.median((first[rid]-started)/1e6 for rid in rids),
   "prefill_operator_ms":l["operator_ms"],"all_kda_operator_ms":m["kda_operator_ms"]}
  if CFG.get("prefill_flow"):
   assert l["prefill_node"]==name and m["prefill_cpp_calls"]==20
   metric.update(prefill_recurrence_outer_ms=l["operator_phase_ms"]["recurrence"],
                 all_kda_cpp_ms=m["kda_cpp_ms"])
   assert 0<metric["prefill_kernel_ms"]<=metric["prefill_operator_ms"]<=metric["layer1_ms"]<=metric["model_forward_ms"]
 growth=[]
 for m in models:
  delta={k:m["counters_after"][k]-v for k,v in m["counters_before"].items()}
  growth.append(delta)
  if phase=="main" and (not decode or m["mode"]=="DECODE"):
   assert all(v==0 for v in delta.values()),("STEADY_WORKSPACE_FAILURE",sample,m["mode"],delta)
 assert all(v>0 for v in metric.values()),metric
 request_clocks=[{"rid":rid,"ttft_ms":(first[rid]-started)/1e6,
  "e2e_ms":(completed[rid]-started)/1e6,"decode_e2e_ms":(completed[rid]-first[rid])/1e6} for rid in rids]
 ranked=sorted(request_clocks,key=lambda r:(r["e2e_ms"],r["rid"]))
 middle=ranked[B//2:B//2+1] if B%2 else ranked[B//2-1:B//2+1]
 for metric_name,field in (("e2e_prefill_ms","ttft_ms"),("e2e_decode_ms","decode_e2e_ms"),("e2e_total_ms","e2e_ms")):
  metric[metric_name]=statistics.mean(r[field] for r in middle)
 assert abs(metric["e2e_total_ms"]-metric["e2e_prefill_ms"]-metric["e2e_decode_ms"])<1e-7
 row={"sample":sample,"case":key,"job":job,"variant":name,"phase":phase,"arm":arm,
 "metrics":metric,"input_sha256":digest(ids),"output_sha256":outsha,"output_ids":outputs,
 "workspace_delta":growth,"workspace_measured_indices":list(range(1,len(growth))) if decode else [0],"coverage":{"extend":1,"decode":63 if decode else 0,"batch":B,"input_length":L,"cached_tokens":0},
 "workers":models[-1]["workers"],"elapsed_ms":(finished-started)/1e6,
 "request_clocks":request_clocks,"e2e_middle_rids":[r["rid"] for r in middle]}
 if detail:row["detail"]=layers
 if c["storage_audit"]:row["storage_audit"]=[x["raw_input_storage"] for x in layers]
 with RAW.open("a") as f:f.write(json.dumps(row,separators=(",",":"))+"\n")
 return row
try:
 check()
 try:get("/get_model_info")
 except Exception:pass
 else:raise RuntimeError("Port30000 occupied")
 from ipc_cleanup import cleanup
 status["ipc_cleanup_before"]=cleanup()
 assert not status["ipc_cleanup_before"].get("deferred_unreadable_pids"),status["ipc_cleanup_before"]
 package=Path(importlib.util.find_spec("sglang").origin).parent
 status["installed_sglang_sha256"]={}
 for rel,expected_sha in PLAN["sglang_source_sha256"].items():
  actual=sha(package/rel);assert actual==expected_sha,(rel,actual,expected_sha)
  status["installed_sglang_sha256"][rel]=actual
 if CFG.get("llama_prefill") and not CFG.get("float_env_diagnostics"):
  subprocess.run([sys.executable,str(HERE/"verify_llama_transplant.py"),"--config",args.config,
   "--dest",str(DEST/"llama_transplant.json"),"--isolation-dir",args.isolation_dir],check=True)
  status["llama_transplant_complete"]=True;write(STATUS,status)
 cmd=[sys.executable]+PLAN["original_command"][1:]
 def option(key,value):
  if key in cmd:cmd[cmd.index(key)+1]=str(value)
  else:cmd.extend([key,str(value)])
 max_tokens=max(8192,max((int(j.get("length",128))*int(j.get("batch",1)) for j in CFG["jobs"]),default=8192))
 for k,v in (("--chunked-prefill-size",-1),("--max-prefill-tokens",max_tokens),
 ("--max-running-requests",32),("--max-mamba-cache-size",32)):option(k,v)
 env={**os.environ,"LD_PRELOAD":"","PYTHONPATH":str(PACKAGE/"runtime/plugin"),"AMX_KDA_ENABLED":"1",
 "AMX_HEAD_ABLATION_CONTROL":str(CONTROL),"AMX_HEAD_ABLATION_TRACE":str(TRACE),"AMX_PAPER_MODEL_TRACE":str(MTRACE),
 "AMX_PAPER_CAPTURE_DIR":str(DEST/"captures"),"AMX_MOE_DEFAULT_VARIANT":"candidate",
 "AMX_KDA_SCRATCH_AUDIT":"1","AMX_PREFILL_FLOW":"1" if CFG.get("prefill_flow") else "0",
 "AMX_PREFILL_NATIVE_DIRECTORY":CFG.get("prefill_binary_directory","kda_head_reuse_20261202"),
 "AMX_PREFILL_GRAPH_DIRECTORY":CFG.get("graph_binary_directory","kda_paper_balanced_20261207"),
 "AMX_LLAMA_PREFILL":"1" if CFG.get("llama_prefill") else "0",
 "AMX_FLOAT_ENV_POLICY":CFG["float_env_policy"],
 "AMX_FLOAT_ENV_DIRECTORY":CFG.get("float_env_binary_directory","kda_float_env"),
 "AMX_FLOAT_ENV_DIAGNOSTICS":"1" if CFG.get("float_env_diagnostics") else "0",
 "AMX_PREFILL_LAYER_TRACE":"1" if CFG.get("prefill_layer_trace") else "0",
 "AMX_DECODE_DIAGNOSTICS":"1" if CFG.get("decode_diagnostics") else "0",
 "AMX_DECODE_COST_DIAGNOSTICS":"1" if CFG.get("decode_cost_diagnostics") else "0",
 "AMX_DECODE_DESIGN_DIAGNOSTICS":"1" if CFG.get("decode_design_diagnostics") else "0",
 "AMX_DECODE_CPP_CLOCK":"1" if CFG["decode_cpp_clock"] else "0",
 "AMX_DECODE_LAYER_CLOCK":"1" if CFG.get("decode_layer_clock") else "0",
 "AMX_DECODE_FIXED_PROJECTION":"1" if CFG.get("fixed_projection") else "0",
 "AMX_DECODE_CACHE_POLICY":CFG["decode_cache_policy"],
 "AMX_BENCH_CPU_PLAN":json.dumps(PLACEMENT),
 "AMX_MOE_WORKSPACE_MAX_TOKENS":str(max_tokens),
 "AMX_COOP_MAX_PREFILL_TOKENS":str(max_tokens),"AMX_POOL_MAX_BYTES":str(8<<30),
 "SGLANG_CPU_OMP_THREADS_BIND":",".join(map(str,cpus)),"OMP_NUM_THREADS":str(P),
 "OMP_THREAD_LIMIT":str(CFG.get("thread_limit",P)),"OMP_MAX_ACTIVE_LEVELS":"1","OMP_TOOL":"disabled",
 "OMP_PROC_BIND":"true","OMP_PLACES":",".join("{"+str(x)+"}" for x in cpus),
 "OMP_WAIT_POLICY":CFG.get("wait_policy","ACTIVE"),"MKL_NUM_THREADS":str(P),
 "OPENBLAS_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1",
 "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION":"false","SGLANG_DIAG_BYPASS_HEALTH_GENERATE":"1"}
 from openmp_config import configure
 assert CFG.get("thread_limit",P) in (P,2*P)
 configure(env,cpus,CFG.get("openmp_runtime","gomp"),CFG.get("barrier_pattern"),CFG.get("hot_team_mode",0))
 if "gomp_spincount" in CFG:env["GOMP_SPINCOUNT"]=str(CFG["gomp_spincount"])
 for k in ("AMX_HEAD_ABLATION","AMX_PAPER_PREFILL","AMX_DIAG_CONTROL","AMX_UNIFIED_TRACE",
 "MALLOC_MMAP_THRESHOLD_","MALLOC_TRIM_THRESHOLD_","AMX_MOE_VARIANT_CONTROL","AMX_POOL_SERVING",
 "AMX_MOE_WORKSPACE_SERVING","AMX_FUSED_GATE_E2E"):env.pop(k,None)
 status.update(command=cmd,environment={k:v for k,v in env.items() if k.startswith(("AMX_","OMP_","MKL_","KMP_","SGLANG_"))},client_cpus=sorted(os.sched_getaffinity(0)))
 assert status["client_cpus"]==[CLIENT_CPU]
 write(STATUS,status)
 # Spawn on the compute mask, then return the client to its separate support core.
 os.sched_setaffinity(0,cpus)
 try:
  with LOG.open("w") as f:server=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 finally:os.sched_setaffinity(0,{CLIENT_CPU})
 watch.register_server(server)
 status["server_pid"]=server.pid;write(STATUS,status)
 deadline=time.monotonic()+900
 while True:
  check()
  if server.poll() is not None:raise RuntimeError(f"server startup exit {server.returncode}")
  if time.monotonic()>deadline:raise RuntimeError("server readiness timeout")
  try:
   info=get("/server_info")
   if "The server is fired up and ready to roll!" not in LOG.read_text():time.sleep(3);continue
   assert info["device"]=="cpu" and info["disable_radix_cache"] and info["chunked_prefill_size"]==-1,info
   break
  except Exception:time.sleep(3)
 status["server_info"]=info
 from service_affinity import isolate
 status["service_affinity"]=isolate(server.pid,cpus,PLACEMENT["support_cpus"][:-1]);write(STATUS,status)
 if CFG.get("decode_diagnostics"):
  sampler_env={**os.environ,"LD_PRELOAD":"","PYTHONPATH":"","AMX_KDA_ENABLED":"0","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
  "AMX_BENCH_SAMPLER_CPU":str(PLACEMENT["sampler_cpu"])}
  thread_sampler=subprocess.Popen([sys.executable,str(HERE/"diagnose_decode.py"),"--pid",
   str(status["service_affinity"]["compute_scheduler_pid"]),"--out",str(DEST/"thread_samples.jsonl")],env=sampler_env)
 warm_jobs=list(CFG["jobs"]);warmed=set()
 for j in warm_jobs:
  names=list(dict.fromkeys(j["contrast"]))
  for name in names:
   warm_key=(j["kind"],int(j.get("length",128)),int(j.get("batch",1)),bool(j.get("natural")),name,j.get("prefill_variant"))
   if CFG.get("deduplicate_warmups") and warm_key in warmed:continue
   warmed.add(warm_key)
   # Capture-only jobs need one actual request per geometry, not a second warm request.
   for rep in range(1 if args.warm_only and CFG.get("capture_once") else 2):
    geometry=(j["kind"],int(j.get("length",128)),int(j.get("batch",1)),bool(j.get("natural")))
    capture=bool(CFG.get("capture") and name==j["contrast"][0] and rep==0 and geometry not in captured_geometry)
    r=generate(j,name,"warmup",f"warm_{j['id']}_{name}_{rep}",capture=capture)
    if capture:captured_geometry.add(geometry)
    status["warmups"].append(r["sample"]);write(STATUS,status)
   print("CLEAN_WARM",args.load,j["id"],name,r["metrics"],flush=True)
 if not args.warm_only:
  schedule=[(rep,j) for j in CFG["jobs"] for rep in range(j.get("pairs",CFG.get("pairs",3)))]
  for rep,j in schedule:
   a,c=j["contrast"];arms=[]
   for role,name in (("A1",a),("C",c),("A2",a)):
    samples=[]
    for n in range(j.get("samples_per_arm",CFG.get("samples_per_arm",1))):
     r=generate(j,name,"main",f"{j['id']}_r{rep}_{role}")
     samples.append(r["sample"])
    arms.append({"role":role,"variant":name,"samples":samples})
   status["pairs"].append({"case":j["id"],"round":rep,"arms":arms});write(STATUS,status)
   print("CLEAN_PAIR",args.load,j["id"],rep,len(status["pairs"]),r["metrics"],flush=True)
 status["sampling_complete"]=True;status["sample_count"]=sample_count;status["finished_unix"]=time.time();status["host_after"]=host_check();write(STATUS,status)
 print("CLEAN_LOAD_COMPLETE",DEST,flush=True)
except BaseException as e:
 status["error"]=repr(e);write(STATUS,status);raise
finally:
 if thread_sampler is not None and thread_sampler.poll() is None:
  thread_sampler.terminate()
  try:thread_sampler.wait(timeout=5)
  except subprocess.TimeoutExpired:thread_sampler.kill();thread_sampler.wait()
 if server is not None and server.poll() is None:
  os.killpg(server.pid,signal.SIGTERM)
  try:server.wait(timeout=45)
  except subprocess.TimeoutExpired:os.killpg(server.pid,signal.SIGKILL);server.wait()

 try:
  status["server_exited"]=server is None or server.poll() is not None
  if "cleanup" in globals():
   status["ipc_cleanup_after_attempts"]=[]
   # Owned service teardown can briefly make /proc maps unreadable.
   cleanup_deadline=time.monotonic()+15
   while True:
    status["ipc_cleanup_after"]=cleanup()
    status["ipc_cleanup_after_attempts"].append(status["ipc_cleanup_after"])
    if not status["ipc_cleanup_after"].get("deferred_unreadable_pids") or time.monotonic()>=cleanup_deadline:break
    time.sleep(.25)
  watch.check()
  status["complete"]=bool(status.get("sampling_complete")) and status["server_exited"] and not status.get("error") and not status.get("ipc_cleanup_after",{}).get("deferred_unreadable_pids")
  if status["complete"] and CFG.get("prefill_flow"):
   subprocess.run([sys.executable,str(HERE/"verify_prefill_paper.py"),"--config",args.config,
    "--dest",str(DEST/"prefill_functional_workers.json"),"--isolation-dir",args.isolation_dir],check=True)
   status["prefill_functional_complete"]=True
 except BaseException as e:
  status["complete"]=False;status["postcheck_error"]=repr(e);raise
 finally:
  watch.close()
  fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
  status["isolation_failure"]=watch.failure
  write(STATUS,status)

