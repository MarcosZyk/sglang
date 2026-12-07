"""Fixed-core, varying-length A3B prefill and matched ablations. Docker only."""
from pathlib import Path
import argparse,datetime,hashlib,importlib.util,json,os,random,signal,subprocess,sys,time,urllib.request
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"config.json").read_text())
OLD=ROOT/"reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4"
PLAN=json.loads((OLD/"plan.json").read_text());PAYLOAD=json.loads((OLD/"payload.json").read_text())
source=PAYLOAD[next(c for c in PLAN["cases"] if c["case_id"]=="L_B1")["requests"][0]]["input_ids"]
assert len(source)==6843
inputs={str(L):(source+source[1:]*((L//(len(source)-1))+1))[:L] for L in CFG["lengths"]}
p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);p.add_argument("--pilot",action="store_true")
args=p.parse_args();assert args.seed in CFG["model_load_seeds"]
kind="pilot" if args.pilot else "main"
DEST=ROOT/"reports/kda_system/prefill_paper_20261203/serving"/(f"{kind}_{args.seed}_"+datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
DEST.mkdir(parents=True,exist_ok=False)
STATUS=DEST/"status.json";CONTROL=DEST/"control.json";AB=DEST/"ab_control.json";COOP=DEST/"coop_control.json"
TRACE=DEST/"layer_trace.jsonl";MTRACE=DEST/"model_trace.jsonl";LOG=DEST/"server.log"
captures=ROOT/"reports/kda_system/prefill_paper_20261203/captures"
BASE="http://127.0.0.1:30000";server=None
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):
 temp=p.with_suffix(p.suffix+".tmp");temp.write_text(json.dumps(obj,indent=2)+"\n");temp.replace(p)
def records(path):return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
def get(path):
 with urllib.request.urlopen(BASE+path,timeout=5) as r:return json.load(r)
def set_control(name,L,phase,arm,capture=False):
 write(CONTROL,{"variant":name,"case":f"L{L}","length":L,"phase":phase,"arm":arm,"capture":capture})
 write(AB,{"variant":"baseline" if name=="G" else "amx"})
 write(COOP,{"variant":"coop","case":f"L{L}","phase":phase})
status={"complete":False,"pilot":args.pilot,"seed":args.seed,"config":CFG,
 "config_sha256":sha(HERE/"config.json"),"rows":[],"pairs":[],"warmups":[],
 "model_revision":PLAN["model_revision"],"image_digest":"sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503",
 "graph_receipt":json.loads((HERE/"generated/receipt.json").read_text()),
 "source_sha256":{str(x.relative_to(HERE)):sha(x) for x in list(HERE.glob("*.py"))+[HERE/"plugin/sitecustomize.py"]},
 "input_ids_sha256":{L:hashlib.sha256(json.dumps(v,separators=(",",":")).encode()).hexdigest() for L,v in inputs.items()},
 "output_tokens":1,"measurement_boundaries":{"kernel":"selected layer1 recurrence core","layer":"inclusive decoder layer1","model":"inclusive synchronous model forward","e2e":"submit to first token"},
 "fixed_decode":"no DECODE forwards; single generated token"}
write(DEST/"input_ids.json",inputs)
for path in (TRACE,MTRACE):path.write_text("")
set_control("G",0,"startup","startup")
write(STATUS,status)
def generate(L,name,phase,arm,capture=False):
 set_control(name,L,phase,arm,capture)
 rid=f"paper_{args.seed}_{L}_{phase}_{arm}"
 body={"rid":[rid],"input_ids":[inputs[str(L)]],"sampling_params":{"max_new_tokens":1,"temperature":0,"ignore_eos":True},"stream":True}
 req=urllib.request.Request(BASE+"/generate",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
 started=time.perf_counter_ns();first=None;final=None
 with urllib.request.urlopen(req,timeout=1500) as response:
  for raw in response:
   if not raw.startswith(b"data:"):continue
   data=raw[5:].strip()
   if data==b"[DONE]":break
   event=json.loads(data)
   if "error" in event:raise RuntimeError(str(event["error"]))
   final=event
   if first is None and event.get("output_ids"):first=time.perf_counter_ns()
 finished=time.perf_counter_ns();assert final is not None and first is not None
 info=final["meta_info"]
 assert info["id"]==rid and info["prompt_tokens"]==L and info["completion_tokens"]==1 and info.get("cached_tokens",0)==0,info
 assert len(final["output_ids"])==1
 lc=[r for r in records(TRACE) if r["arm"]==arm and r["phase"]==phase]
 mc=[r for r in records(MTRACE) if r["control"]["arm"]==arm and r["control"]["phase"]==phase]
 assert len(lc)==len(mc)==1,(L,name,lc,mc)
 l,m=lc[0],mc[0]
 assert l["mode"]==m["mode"]=="EXTEND" and l["tokens"]==m["tokens"]==L
 assert l["batch_size"]==m["batch_size"]==1 and l["prefix_lens"]==[0]
 assert l["operator_calls"]==1 and m["kda_calls"]==20
 assert m["workers"]["threads"]==CFG["cores"]
 metrics={"prefill_kernel_ms":l["operator_phase_ms"]["recurrence"],"prefill_layer_ms":l["layer_ms"],
          "model_prefill_ms":m["model_ms"],"e2e_prefill_ms":(first-started)/1e6}
 assert all(v>0 for v in metrics.values()) and metrics["prefill_kernel_ms"]<metrics["prefill_layer_ms"]<metrics["model_prefill_ms"]
 delta={k:m["counters_after"][k]-m["counters_before"][k] for k in m["counters_before"]}
 if phase=="main":assert all(delta[k]==0 for k in ("head_growth","cw64_growth","pool_misses")),delta
 row={"length":L,"variant":name,"phase":phase,"arm":arm,"rid":rid,"metrics":metrics,
      "operator_phase_ms":l["operator_phase_ms"],"graph_wall_ms":l["operator_wall_ms"],
      "all_kda_graph_wall_ms":m["kda_graph_wall_ms"],"output_ids":final["output_ids"],
      "coverage":{"prefill_calls":1,"prefill_tokens":[L],"batch":1,"decode_calls":0,"prefix_lens":[0],"all_kda_calls":20},
      "counter_delta":delta,"elapsed_ms":(finished-started)/1e6}
 return row
try:
 try:get("/get_model_info")
 except Exception:pass
 else:raise RuntimeError("Port30000 occupied")
 package=Path(importlib.util.find_spec("sglang").origin).parent
 status["installed_sglang_sha256"]={}
 for rel,digest in PLAN["sglang_source_sha256"].items():
  actual=sha(package/rel);assert actual==digest,(rel,actual,digest)
  status["installed_sglang_sha256"][rel]=actual
 sys.path.insert(0,str(ROOT/"research/kda_system"))
 from balanced_affinity import configure,verify
 cpus=configure(CFG["cores"])
 import torch
 torch.set_num_threads(CFG["cores"]);torch.set_num_interop_threads(1)
 status["launch_workers"]=verify(CFG["cores"],cpus);os.sched_setaffinity(0,cpus)
 cmd=[sys.executable]+PLAN["original_command"][1:]
 for key,value in (("--chunked-prefill-size",CFG["chunked_prefill_size"]),("--max-prefill-tokens",max(CFG["lengths"]))):
  assert cmd.count(key)==1;cmd[cmd.index(key)+1]=str(value)
 status["command"]=cmd
 env={**os.environ,"LD_PRELOAD":"","PYTHONPATH":str(HERE/"plugin"),
      "AMX_PAPER_PREFILL":"1","AMX_HEAD_ABLATION_CONTROL":str(CONTROL),"AMX_HEAD_ABLATION_TRACE":str(TRACE),
      "AMX_PAPER_MODEL_TRACE":str(MTRACE),"AMX_PAPER_CAPTURE_DIR":str(captures),
      "AMX_KDA_COOP_E2E":"1","AMX_KDA_AB_CONTROL":str(AB),"AMX_KDA_COOP_CONTROL":str(COOP),
      "AMX_KDA_COOP_TRACE":str(DEST/"unused_coop_trace.jsonl"),
      "AMX_MOE_DEFAULT_VARIANT":"candidate","AMX_MOE_WORKSPACE_MAX_TOKENS":str(max(CFG["lengths"])),
      "AMX_COOP_MAX_PREFILL_TOKENS":str(max(CFG["lengths"])),"AMX_POOL_MAX_BYTES":str(8<<30),
      "SGLANG_CPU_OMP_THREADS_BIND":",".join(map(str,cpus)),
      "OPENBLAS_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1",
      "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION":"false","SGLANG_DIAG_BYPASS_HEALTH_GENERATE":"1"}
 for key in ("OMP_PLACES","OMP_PROC_BIND","OMP_WAIT_POLICY","AMX_DIAG_CONTROL","AMX_UNIFIED_TRACE",
             "MALLOC_MMAP_THRESHOLD_","MALLOC_TRIM_THRESHOLD_","AMX_MOE_VARIANT_CONTROL","AMX_POOL_SERVING",
             "AMX_MOE_WORKSPACE_SERVING","AMX_FUSED_GATE_E2E","AMX_HEAD_ABLATION"):
  env.pop(key,None)
 status["frozen_env"]={k:v for k,v in env.items() if k.startswith(("AMX_","OMP_","MKL_","SGLANG_","OPENBLAS_","NUMEXPR_"))}
 write(STATUS,status)
 with LOG.open("w") as f:server=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 status["server_pid"]=server.pid;write(STATUS,status)
 deadline=time.monotonic()+900
 while True:
  if time.monotonic()>deadline:raise RuntimeError("startup timeout")
  if server.poll() is not None:raise RuntimeError(f"startup exit {server.returncode}")
  try:
   info=get("/server_info")
   if "The server is fired up and ready to roll!" not in LOG.read_text():time.sleep(3);continue
   assert info["device"]=="cpu" and info["disable_radix_cache"] and info["chunked_prefill_size"]==CFG["chunked_prefill_size"]
   break
  except Exception:time.sleep(3)
 status["server_info"]=info;write(STATUS,status)
 rng=random.Random(12203+args.seed)
 for L in CFG["lengths"]:
  names=list(CFG["variants"]);rng.shuffle(names)
  for name in names:
   for rep in range(CFG["warmup_rounds"]):
    arm=f"warm_{L}_{name}_{rep}"
    row=generate(L,name,"warmup",arm,capture=bool(args.pilot and name=="G" and rep==0))
    status["warmups"].append(row);write(STATUS,status)
   print("PAPER_WARM",kind,args.seed,L,name,round(row["metrics"]["model_prefill_ms"],2),row["counter_delta"],flush=True)
 if not args.pilot:
  for rep in range(CFG["rounds"]):
   jobs=[(L,pair) for L in CFG["lengths"] for pair in CFG["contrasts"]];rng.shuffle(jobs)
   for L,(base,candidate) in jobs:
    arms=[]
    for role,name in (("a",base),("c",candidate),("b",base)):
     arm=f"L{L}_r{rep}_{base}_to_{candidate}_{role}"
     status["active"]={"length":L,"variant":name,"round":rep,"arm":arm};write(STATUS,status)
     row=generate(L,name,"main",arm);status["rows"].append(row);arms.append(arm);write(STATUS,status)
    status["pairs"].append({"length":L,"round":rep,"baseline":base,"candidate":candidate,"arms":arms});write(STATUS,status)
    r=status["rows"][-2]
    print("PAPER_PAIR",args.seed,rep,L,base,candidate,"kernel",round(r["metrics"]["prefill_kernel_ms"],3),
          "model",round(r["metrics"]["model_prefill_ms"],1),"pairs",len(status["pairs"]),flush=True)
 all_rows=status["warmups"]+status["rows"]
 status["parity"]={}
 for L in CFG["lengths"]:
  selected=[r for r in all_rows if r["length"]==L]
  byvariant={name:{tuple(r["output_ids"]) for r in selected if r["variant"]==name} for name in CFG["variants"]}
  assert all(len(v)==1 for v in byvariant.values()),(L,byvariant)
  amx={next(iter(byvariant[name])) for name in ("S1","S2","S3")}
  assert len(amx)==1,(L,byvariant)
  status["parity"][str(L)]={"within_variant":True,"S1_S2_S3":True,"G_to_S3":byvariant["G"]==byvariant["S3"],
                         "S64_to_S1":byvariant["S64"]==byvariant["S1"]}
 status["complete"]=True;status["active"]=None;write(STATUS,status)
 print("PAPER_SERVING_COMPLETE",kind,args.seed,DEST,flush=True)
except BaseException as e:
 status["error"]=repr(e);write(STATUS,status);raise
finally:
 if server is not None and server.poll() is None:
  os.killpg(server.pid,signal.SIGTERM)
  try:server.wait(timeout=45)
  except subprocess.TimeoutExpired:os.killpg(server.pid,signal.SIGKILL);server.wait()
