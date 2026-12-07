"""Three-process A3B fair GPU-flow CPU port vs AMX comparison with common graph engineering."""
from pathlib import Path
import datetime,fcntl,hashlib,importlib.util,json,os,signal,subprocess,sys,time,urllib.request
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
DEST=ROOT/"reports/kda_system/short_conv_support_20261127/graph_joint_fair_v1"
CODE=ROOT/"research/kda_system/short_conv_support_20261127/graph_joint_20261127"
plan=json.loads((DEST/"plan.json").read_text())
payload=json.loads((DEST/"payload.json").read_text())
manifest=json.loads((DEST/"manifest.json").read_text())
assert manifest["complete"] and plan["expected_cohorts"]==len(plan["cases"])*len(plan["labels"])*plan["independent_server_processes"]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
 path=Path(path);tmp=path.with_suffix(path.suffix+".tmp");tmp.write_text(json.dumps(value,indent=2)+"\n");tmp.replace(path)
def verify_sources():
 assert sha(DEST/"plan.json")==manifest["plan_sha256"]
 for name,digest in manifest["code_sha256"].items():assert sha(CODE/name)==digest,name
 assert sha(DEST/"payload.json")==manifest["payload_sha256"]
 for name,digest in manifest["plugin_sha256"].items():assert sha(DEST/"plugin"/name)==digest,name
 for receipt in manifest["conv_binaries"].values():
  assert sha(ROOT/receipt["source"])==receipt["source_sha256"]
  assert sha(ROOT/receipt["binary"])==receipt["binary_sha256"]
 sg=Path(importlib.util.find_spec("sglang").origin).parent
 for rel,digest in plan["sglang_source_sha256"].items():assert sha(sg/rel)==digest,rel
verify_sources()
status_path=DEST/"status.json";assert not status_path.exists()
status=dict(complete=False,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            expected_cohorts=plan["expected_cohorts"],active="starting",rows=[],warmups=[],diagnostics=[],servers=[])
control=DEST/"control.json";server=None;BASE="http://127.0.0.1:30000"
def save():write(status_path,status)
def get(endpoint):
 with urllib.request.urlopen(BASE+endpoint,timeout=5) as response:return json.load(response)
def set_control(label,measurement,profile,case_id,geometry=True):
 write(control,dict(label=label,measurement=measurement,profile=profile,geometry=geometry,
   case_id=case_id,verify_gate=measurement.startswith(("warmup","shape_warmup"))))
def generate(case,label,measurement,profile=False,output_tokens_override=None):
 set_control(label,measurement,profile,case["case_id"])
 names=case["requests"];requests=[payload[name] for name in names]
 assert len({r["output_tokens"] for r in requests})==1
 output_tokens=requests[0]["output_tokens"] if output_tokens_override is None else output_tokens_override
 assert 1<=output_tokens<=requests[0]["output_tokens"]
 body=dict(rid=[measurement+"_"+name for name in names],
           input_ids=[r["input_ids"] for r in requests],
           sampling_params=dict(max_new_tokens=output_tokens,temperature=0,ignore_eos=True),
           stream=True)
 req=urllib.request.Request(BASE+"/generate",
                            data=json.dumps(body,separators=(",",":")).encode(),
                            headers={"Content-Type":"application/json"})
 first=[None]*len(names);last=[None]*len(names);finished=[None]*len(names);final=[None]*len(names)
 origin=time.perf_counter_ns()
 with urllib.request.urlopen(req,timeout=900) as response:
  for raw in response:
   if not raw.startswith(b"data:"):continue
   event=raw[5:].strip()
   if event==b"[DONE]":break
   item=json.loads(event)
   if "error" in item:raise RuntimeError(str(item["error"]))
   now=time.perf_counter_ns()-origin
   i=item["index"];assert 0<=i<len(names)
   info=item.get("meta_info",{});assert info["id"]==body["rid"][i]
   tokens=info.get("completion_tokens",0)
   if tokens:
    if first[i] is None:first[i]=now
    last[i]=now
   final[i]=item
   if info.get("finish_reason") is not None:
    assert finished[i] is None;finished[i]=now
 outputs=[]
 for i,(name,item) in enumerate(zip(names,requests)):
  assert first[i] is not None and finished[i] is not None and final[i] is not None
  info=final[i]["meta_info"]
  assert info["prompt_tokens"]==item["input_tokens"] and info["completion_tokens"]==output_tokens
  assert info.get("cached_tokens",0)==0
  ids=final[i]["output_ids"];assert len(ids)==output_tokens
  outputs.append(dict(request=name,input_tokens=item["input_tokens"],
      output_tokens=output_tokens,ttft_ms=first[i]/1e6,
      e2e_ms=finished[i]/1e6,output_ids=ids,
      output_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest()))
 row=dict(case=case["case_id"],label=label,measurement=measurement,
          profile_enabled=profile,elapsed_ms=max(x["e2e_ms"] for x in outputs),
          requests=outputs,offered_cohort_size=len(outputs))
 with (DEST/"cohorts.jsonl").open("a") as file:file.write(json.dumps(row,separators=(",",":"))+"\n")
 return row
def stop_server():
 global server
 if server is None:return
 if server.poll() is None:
  try:os.killpg(server.pid,signal.SIGTERM)
  except ProcessLookupError:pass
  try:server.wait(timeout=45)
  except subprocess.TimeoutExpired:os.killpg(server.pid,signal.SIGKILL);server.wait()
 server=None
def interrupted(sig,frame):raise KeyboardInterrupt("campaign interrupted")
signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
save()
try:
 with (ROOT/"reports/servegen_evaluation/.pipeline.lock").open("a+") as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:get("/get_model_info")
  except Exception:pass
  else:raise RuntimeError("Port 30000 occupied")
  sys.path.insert(0,str(ROOT/"research/kda_system"))
  from balanced_affinity import configure,verify
  cpus=configure(64)
  import torch
  torch.set_num_threads(64);torch.set_num_interop_threads(1)
  status["launch_affinity"]=verify(64,cpus);os.sched_setaffinity(0,cpus)
  receipt=json.loads((ROOT/"reports/kimi_linear_e2e/model_receipt.json").read_text())
  assert receipt["complete"] and receipt["revision"]==plan["model_revision"]
  for name,item in receipt["files"].items():
   assert (ROOT/"models/Kimi-Linear-48B-A3B-Instruct"/name).stat().st_size==item["size"]
  cases={case["case_id"]:case for case in plan["cases"]}
  for rep,order in enumerate(plan["orders"]):
   verify_sources()
   os.sched_setaffinity(0,cpus)
   affinity_path=DEST/f"affinity_r{rep}.json"
   env={**os.environ,"LD_PRELOAD":"","PYTHONPATH":str(DEST/"plugin"),
        "AMX_KIMI_CPU_PLUGIN":"1","AMX_KIMI_KDA_VARIANT":"baseline",
        "SGLANG_CPU_OMP_THREADS_BIND":",".join(map(str,cpus)),
        "OPENBLAS_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1",
        "AMX_KIMI_AFFINITY_PATH":str(affinity_path),
        "AMX_DIAG_CONTROL":str(control),
        "AMX_DIAG_PROFILE":str(DEST/f"profile_r{rep}.jsonl"),
        "AMX_REVALIDATION_GEOMETRY":str(DEST/f"geometry_r{rep}.jsonl"),
        "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION":"false",
        "SGLANG_DIAG_BYPASS_HEALTH_GENERATE":"1"}
   for key in ("OMP_PLACES","OMP_PROC_BIND","OMP_WAIT_POLICY","AMX_KIMI_CAPTURE_PATH",
               "AMX_KIMI_PROFILE_PATH","MALLOC_MMAP_THRESHOLD_","MALLOC_TRIM_THRESHOLD_"):
    env.pop(key,None)
   command=[sys.executable]+plan["original_command"][1:]
   set_control("reference_A",f"loading_r{rep}",False,"warmup1024")
   launch=dict(rep=rep,command=command,environment={k:v for k,v in env.items()
          if k.startswith(("AMX_","OMP_","MKL_","SGLANG_")) or k=="LD_PRELOAD"})
   status["servers"].append(launch);status["active"]=dict(phase="loading",rep=rep);save()
   with (DEST/f"server_r{rep}.log").open("w") as log:
    server=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,
                            stderr=subprocess.STDOUT,start_new_session=True)
    launch["pid"]=server.pid;save()
    deadline=time.monotonic()+900
    while True:
     if server.poll() is not None:raise RuntimeError(f"server exit before ready: {server.returncode}")
     try:
      info=get("/get_model_info");state=get("/server_info")
      assert info["model_type"]=="kimi_linear" and not info["has_image_understanding"]
      assert state["device"]=="cpu" and state["max_running_requests"]==8 and state["disable_radix_cache"]
      launch["model_info"]=dict(model_type=info["model_type"],version=state.get("version"),
                                device=state["device"],max_running_requests=state["max_running_requests"])
      break
     except Exception:
      if time.monotonic()>deadline:raise RuntimeError("server readiness timeout")
      time.sleep(5)
    for label in plan["labels"]:
     status["active"]=dict(phase="warmup",rep=rep,label=label);save()
     row=generate(dict(case_id="warmup1024",requests=[plan["warmup_request"]]),
                  label,f"warmup_r{rep}_{label}",output_tokens_override=8)
     row["rep"]=rep;status["warmups"].append(row);save()
    affinity=json.loads(affinity_path.read_text())
    assert affinity["complete"] and sorted(affinity["worker_cpus"])==sorted(cpus)
    assert all(n==1 for n in affinity["worker_affinity_counts"])
    launch["worker_affinity"]=dict(complete=True,one_cpu_per_worker=True,workers=len(cpus));save()
    last_case=None
    for item in order:
     case=cases[item["case"]];label=item["label"]
     if case["case_id"]!=last_case:
      for warm_label in plan["labels"]:
       warm_measurement=f"shape_warmup_{case['case_id']}_r{rep}_{warm_label}"
       status["active"]=dict(phase="case_shape_warmup",rep=rep,case=case["case_id"],label=warm_label);save()
       warm_row=generate(case,warm_label,warm_measurement,
                         output_tokens_override=plan["case_shape_warmup_output_tokens"])
       warm_row["rep"]=rep;status["warmups"].append(warm_row);save()
      last_case=case["case_id"]
     measurement=f"main_{case['case_id']}_r{rep}_{label}"
     status["active"]=dict(phase="measurement",rep=rep,case=case["case_id"],label=label);save()
     row=generate(case,label,measurement);row["rep"]=rep;status["rows"].append(row);save()
     print("A3B_COMMON_CONV",len(status["rows"]),"/",plan["expected_cohorts"],
           rep,case["case_id"],label,round(row["elapsed_ms"],2),flush=True)
   stop_server()
  assert len(status["rows"])==plan["expected_cohorts"]
  assert len(status["warmups"])==plan["expected_case_shape_warmups"]+len(plan["labels"])*plan["independent_server_processes"]
  baseline_output_mismatches=[]
  for rep in range(plan["independent_server_processes"]):
   for case_id in cases:
    pair={row["label"]:row for row in status["rows"] if row["rep"]==rep and row["case"]==case_id}
    assert set(pair)==set(plan["labels"])
    A={x["request"]:x["output_sha256"] for x in pair["reference_A"]["requests"]}
    B={x["request"]:x["output_sha256"] for x in pair["reference_B"]["requests"]}
    assert A.keys()==B.keys()
    O={x["request"]:x["output_sha256"] for x in pair["alternate_gate"]["requests"]}
    C={x["request"]:x["output_sha256"] for x in pair["amx_core"]["requests"]}
    CO={x["request"]:x["output_sha256"] for x in pair["amx_alternate_gate"]["requests"]}
    assert A.keys()==O.keys()==C.keys()==CO.keys()
    requests=[name for name in A if A[name]!=B[name]]
    if requests:baseline_output_mismatches.append(dict(rep=rep,case=case_id,pair="reference_A/B",requests=requests))
    requests=[name for name in A if A[name]!=O[name]]
    if requests:baseline_output_mismatches.append(dict(rep=rep,case=case_id,pair="adaptive/alternate same GPU-flow core",requests=requests))
    requests=[name for name in C if C[name]!=CO[name]]
    if requests:baseline_output_mismatches.append(dict(rep=rep,case=case_id,pair="adaptive/alternate same AMX core",requests=requests))
  status["validation"]=dict(
   same_core_outputs_match=len(baseline_output_mismatches)==0,
   baseline_output_mismatches=baseline_output_mismatches)
  assert status["validation"]["same_core_outputs_match"],status["validation"]
  status["complete"]=True;status["active"]=None
  status["finished_utc"]=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
except BaseException as exc:
 status["error"]=repr(exc);status["active"]=None;save();raise
finally:stop_server()
print("A3B JOINT GRAPH FAIR CAMPAIGN COMPLETE",len(status["rows"]),
      "baseline output mismatch cells",len(status["validation"]["baseline_output_mismatches"]),flush=True)
