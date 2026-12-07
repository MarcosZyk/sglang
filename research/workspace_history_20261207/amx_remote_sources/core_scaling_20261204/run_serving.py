"""Fixed inputs, four real worker budgets, matched baseline/candidate. Docker only."""
from pathlib import Path
import argparse,datetime,hashlib,importlib.util,json,os,random,signal,subprocess,sys,time,urllib.request
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"config.json").read_text())
p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);p.add_argument("--pilot",action="store_true");p.add_argument("--cores",type=int,choices=CFG["cores"],required=True);args=p.parse_args()
OLD=ROOT/"reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4"
PLAN=json.loads((OLD/"plan.json").read_text());PAYLOAD=json.loads((OLD/"payload.json").read_text())
def original(case):return PAYLOAD[next(x for x in PLAN["cases"] if x["case_id"]==case)["requests"][0]]["input_ids"]
source=original("L_B1");L=CFG["prefill_length"];assert len(source)==6843
INPUTS={"prefill":(source+source[1:]*(L//6842+1))[:L],"decode":original("S_B1")[:CFG["decode_input_length"]]}
kind="pilot" if args.pilot else "main"
DEST=ROOT/"reports/kda_system/core_scaling_20261204/serving"/(f"{kind}_{args.seed}_c{args.cores}_"+datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
DEST.mkdir(parents=True,exist_ok=False)
STATUS=DEST/"status.json";CONTROL=DEST/"control.json";TRACE=DEST/"layer_trace.jsonl";MTRACE=DEST/"model_trace.jsonl";LOG=DEST/"server.log"
AB=DEST/"ab_control.json";COOP=DEST/"coop_control.json";BASE="http://127.0.0.1:30000";server=None
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
 t=p.with_suffix(p.suffix+".tmp");t.write_text(json.dumps(x,indent=2)+"\n");t.replace(p)
def get(path):
 with urllib.request.urlopen(BASE+path,timeout=5) as r:return json.load(r)
def records(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def set_control(phase,n,name,arm,measure,capture=False):
 write(CONTROL,{"workload":phase,"cores":n,"variant":name,"case":phase,"phase":measure,"arm":arm,"capture":capture})
 write(AB,{"variant":"baseline" if name=="G" else "amx"});write(COOP,{"variant":"coop"})
status={"complete":False,"pilot":args.pilot,"seed":args.seed,"cores":args.cores,"config":CFG,"rows":[],"pairs":[],"warmups":[],
 "started_unix":time.time(),"ipc_before":[p.name for p in Path("/dev/shm").glob("deepspeed_allreduce_buffer_*")],
 "image_digest":"sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503","model_revision":PLAN["model_revision"],
 "source_sha256":{str(p.relative_to(HERE)):sha(p) for p in list(HERE.glob("*.py"))+[HERE/"plugin/sitecustomize.py"]},
 "native_manifest":json.loads((HERE/"frozen_inputs/manifest.json").read_text()),
 "input_sha256":{k:hashlib.sha256(json.dumps(v,separators=(",",":")).encode()).hexdigest() for k,v in INPUTS.items()},
 "binding_protocol":"Independent process per core budget; sorted OMP_PLACES matching SGLang order; OMP_PROC_BIND=true and THREAD_LIMIT=n; inspect real workers before model clock; no model-path thread reconfiguration."}
write(DEST/"input_ids.json",INPUTS)
for p in (TRACE,MTRACE):p.write_text("")
set_control(CFG["phases"][0],args.cores,"S3" if CFG["phases"][0]=="prefill" else "Base","startup","startup")
write(STATUS,status)
def generate(phase,n,name,arm,measure,capture=False):
 set_control(phase,n,name,arm,measure,capture)
 ids=INPUTS[phase];tokens=1 if phase=="prefill" else (8 if measure=="warmup" or args.pilot else CFG["decode_output_tokens"])
 rid=f"core_{args.seed}_{phase}_{n}_{arm}"
 body={"rid":[rid],"input_ids":[ids],"sampling_params":{"max_new_tokens":tokens,"temperature":0,"ignore_eos":True},"stream":True}
 request=urllib.request.Request(BASE+"/generate",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
 first=None;final=None;start=time.perf_counter_ns()
 with urllib.request.urlopen(request,timeout=1500) as response:
  for raw in response:
   if not raw.startswith(b"data:"):continue
   item=raw[5:].strip()
   if item==b"[DONE]":break
   event=json.loads(item)
   if "error" in event:raise RuntimeError(str(event["error"]))
   final=event
   if first is None and event.get("output_ids"):first=time.perf_counter_ns()
 finish=time.perf_counter_ns();assert final is not None and first is not None
 info=final["meta_info"]
 assert info["id"]==rid and info["prompt_tokens"]==len(ids) and info["completion_tokens"]==tokens and info.get("cached_tokens",0)==0
 assert len(final["output_ids"])==tokens
 lc=[r for r in records(TRACE) if r["arm"]==arm];mc=[r for r in records(MTRACE) if r["control"]["arm"]==arm]
 assert len(lc)==len(mc)==tokens
 assert [r["mode"] for r in mc]==["EXTEND"]+["DECODE"]*(tokens-1)
 assert lc[0]["tokens"]==mc[0]["tokens"]==len(ids) and lc[0]["prefix_lens"]==[0]
 assert all(r["batch_size"]==1 and r["kda_calls"]==20 and r["workers"]["threads"]==n for r in mc)
 assert all(r["operator_calls"]==1 for r in lc)
 selected=list(zip(lc,mc)) if phase=="prefill" else list(zip(lc[1:],mc[1:]))
 assert selected
 if phase=="decode":assert all(l["mode"]==m["mode"]=="DECODE" and l["tokens"]==m["tokens"]==1 for l,m in selected)
 metrics={"kernel_ms":sum(l["operator_phase_ms"]["recurrence"] if phase=="prefill" else l["operator_wall_ms"] for l,m in selected),
 "layer_ms":sum(l["layer_ms"] for l,m in selected)}
 if phase=="prefill":metrics["model_ms"]=sum(m["model_ms"] for l,m in selected)
 delta={k:sum(m["counters_after"][k]-m["counters_before"][k] for l,m in selected) for k in selected[0][1]["counters_before"]}
 if measure=="main":
  assert all(delta[k]==0 for k in ("head_growth","cw64_growth","pool_misses","decode_packs","decode_workspace")),delta
 row={"workload":phase,"cores":n,"variant":name,"arm":arm,"measure":measure,"metrics":metrics,
 "steps":len(selected),"input_length":len(ids),"output_tokens":tokens,"output_ids":final["output_ids"],"workers":mc[0]["workers"],
 "counter_delta":delta,"elapsed_ms":(finish-start)/1e6,"ttft_ms":(first-start)/1e6}
 return row
try:
 try:get("/get_model_info")
 except Exception:pass
 else:raise RuntimeError("Port30000 occupied")
 package=Path(importlib.util.find_spec("sglang").origin).parent
 status["installed_sglang_sha256"]={}
 for rel,digest in PLAN["sglang_source_sha256"].items():
  actual=sha(package/rel);assert actual==digest
  status["installed_sglang_sha256"][rel]=actual
 sys.path.insert(0,str(ROOT/"research/kda_system"))
 from balanced_affinity import configure,verify
 cpus=configure(args.cores)
 import torch
 torch.set_num_threads(args.cores);torch.set_num_interop_threads(1)
 status["launch_workers"]=verify(args.cores,cpus);os.sched_setaffinity(0,cpus)
 cmd=[sys.executable]+PLAN["original_command"][1:]
 for key,value in (("--chunked-prefill-size",-1),("--max-prefill-tokens",L),("--max-running-requests",32),("--max-mamba-cache-size",32)):
  if key in cmd:cmd[cmd.index(key)+1]=str(value)
  else:cmd.extend([key,str(value)])
 status["command"]=cmd
 env={**os.environ,"LD_PRELOAD":"","PYTHONPATH":str(HERE/"plugin"),"AMX_CORE_SCALING":"1","AMX_CORE_STATIC_CORES":str(args.cores),
 "AMX_HEAD_ABLATION_CONTROL":str(CONTROL),"AMX_HEAD_ABLATION_TRACE":str(TRACE),"AMX_PAPER_MODEL_TRACE":str(MTRACE),
 "AMX_PAPER_CAPTURE_DIR":str(ROOT/"reports/kda_system/core_scaling_20261204/captures"),
 "AMX_KDA_COOP_E2E":"1","AMX_KDA_AB_CONTROL":str(AB),"AMX_KDA_COOP_CONTROL":str(COOP),"AMX_KDA_COOP_TRACE":str(DEST/"unused_coop_trace.jsonl"),
 "AMX_MOE_DEFAULT_VARIANT":"candidate","AMX_MOE_WORKSPACE_MAX_TOKENS":str(L),"AMX_COOP_MAX_PREFILL_TOKENS":str(L),
 "AMX_POOL_MAX_BYTES":str(8<<30),"SGLANG_CPU_OMP_THREADS_BIND":",".join(map(str,cpus)),
 "OPENBLAS_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1","SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION":"false","SGLANG_DIAG_BYPASS_HEALTH_GENERATE":"1"}
 for k in ("OMP_PLACES","OMP_PROC_BIND","OMP_WAIT_POLICY","AMX_DIAG_CONTROL","AMX_UNIFIED_TRACE","MALLOC_MMAP_THRESHOLD_","MALLOC_TRIM_THRESHOLD_",
 "AMX_MOE_VARIANT_CONTROL","AMX_POOL_SERVING","AMX_MOE_WORKSPACE_SERVING","AMX_FUSED_GATE_E2E","AMX_HEAD_ABLATION","AMX_PAPER_PREFILL"):
  env.pop(k,None)
 env["OMP_PLACES"]=",".join("{"+str(cpu)+"}" for cpu in sorted(cpus))
 env["OMP_PROC_BIND"]="true";env["OMP_THREAD_LIMIT"]=str(args.cores)
 status["frozen_env"]={k:v for k,v in env.items() if k.startswith(("AMX_","OMP_","MKL_","SGLANG_","OPENBLAS_","NUMEXPR_"))}
 write(STATUS,status)
 with LOG.open("w") as stream:server=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
 status["server_pid"]=server.pid;write(STATUS,status)
 deadline=time.monotonic()+900
 while True:
  assert time.monotonic()<deadline,"startup timeout"
  if server.poll() is not None:raise RuntimeError(f"startup exit {server.returncode}")
  try:
   info=get("/server_info")
   if "The server is fired up and ready to roll!" not in LOG.read_text():time.sleep(3);continue
   assert info["device"]=="cpu" and info["disable_radix_cache"] and info["chunked_prefill_size"]==-1
   break
  except Exception:time.sleep(3)
 status["server_info"]=info;write(STATUS,status)
 rng=random.Random(20261204+args.seed);order=[args.cores]
 status["core_order"]=order;write(STATUS,status)
 for n in order:
  phases=list(CFG["phases"]);rng.shuffle(phases)
  for phase in phases:
   names=["G","S3"] if phase=="prefill" else ["Base","FuseRow1"]
   for name in names:
    for rep in range(CFG["warmups"]):
     arm=f"warm_{phase}_{n}_{name}_{rep}"
     row=generate(phase,n,name,arm,"warmup",capture=bool(args.pilot and phase=="prefill" and name=="G" and rep==0))
     status["warmups"].append(row);write(STATUS,status)
    print("CORE_WARM",args.seed,n,phase,name,"verified_workers",row["workers"]["threads"],flush=True)
   reps=1 if args.pilot else CFG["rounds"]
   for rep in range(reps):
    arms=[]
    for role,name in (("a",names[0]),("c",names[1]),("b",names[0])):
     arm=f"{phase}_{n}_r{rep}_{role}";row=generate(phase,n,name,arm,"main" if not args.pilot else "pilot")
     status["rows"].append(row);arms.append(arm);write(STATUS,status)
    status["pairs"].append({"workload":phase,"cores":n,"round":rep,"arms":arms});write(STATUS,status)
    print("CORE_PAIR",args.seed,n,phase,rep,status["rows"][-2]["metrics"],flush=True)
 parity={}
 for phase in CFG["phases"]:
  rs=[r for r in status["rows"] if r["workload"]==phase]
  parity[phase]={str(n):len({tuple(r["output_ids"]) for r in rs if r["cores"]==n})==1 for n in [args.cores]}
  parity[phase]["across_cores"]=len({tuple(r["output_ids"]) for r in rs})==1
  assert all(parity[phase].values()),parity
 status["parity"]=parity;status["complete"]=True;write(STATUS,status)
 print("CORE_MODEL_COMPLETE",DEST,flush=True)
except BaseException as e:
 status["error"]=repr(e);write(STATUS,status);raise
finally:
 if server is not None and server.poll() is None:
  os.killpg(server.pid,signal.SIGTERM)
  try:server.wait(timeout=45)
  except subprocess.TimeoutExpired:os.killpg(server.pid,signal.SIGKILL);server.wait()
