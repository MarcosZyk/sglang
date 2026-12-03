"""Pure batch decode, same prefill, paired serving. Docker only."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,signal,subprocess,sys,time,urllib.request,random,statistics,importlib.util
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
PLAN=json.loads((ROOT/"reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4/plan.json").read_text())
PAYLOAD=json.loads((ROOT/"reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4/payload.json").read_text())
CASE=next(x for x in PLAN["cases"] if x["case_id"]=="S_B1")
SOURCE=PAYLOAD[CASE["requests"][0]]["input_ids"][:128]
p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);p.add_argument("--rounds",type=int,default=3)
p.add_argument("--pilot",action="store_true");p.add_argument("--candidate",default="FuseRow1",choices=("FuseRow1",))
p.add_argument("--batches",nargs="+",type=int,default=[1,2,4,8,16])
p.add_argument("--output-tokens",type=int,default=64);args=p.parse_args()
assert all(B in (1,2,4,8,16) for B in args.batches) and len(set(args.batches))==len(args.batches)
assert args.output_tokens>=8 and args.rounds>=1
DEST=ROOT/"reports/kda_system/decode_paper_20261203/serving"/(("pilot" if args.pilot else "main")+f"_{args.seed}_"+
 datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
DEST.mkdir(parents=True)
CONTROL=DEST/"study_control.json";TRACE=DEST/"layer_trace.jsonl";LOG=DEST/"server.log";STATUS=DEST/"status.json"
AB=DEST/"ab_control.json";COOP=DEST/"coop_control.json";CTRACE=DEST/"coop_trace.jsonl"
BASE="http://127.0.0.1:30000";server=None
def write(p,x):p.write_text(json.dumps(x,indent=2)+"\n")
def get(path):
 with urllib.request.urlopen(BASE+path,timeout=5) as r:return json.load(r)
def set_control(name,B,arm,detail=False):
 write(CONTROL,{"variant":name,"case":f"B{B}","phase":"detail" if detail else "main","arm":arm,"detail":detail})
 write(AB,{"variant":"amx"});write(COOP,{"variant":"coop"})
status={"complete":False,"pilot":args.pilot,"seed":args.seed,"rows":[],"pairs":[],"detail_rows":[],
 "model_revision":PLAN["model_revision"],"input_length":len(SOURCE),"output_tokens":args.output_tokens,
 "batches":args.batches,"rounds":args.rounds,
 "started_unix":time.time(),"ipc_before":[p.name for p in Path("/dev/shm").glob("deepspeed_allreduce_buffer_*")],
 "source_ids_sha256":hashlib.sha256(json.dumps(SOURCE).encode()).hexdigest(),
 "fixed_prefill":"S3 C32 pv2 privateW8","decode_kernel_metric":"complete fused decode operator including dispatch; recurrence-only remains N/A",
 "kernel_boundary":"decode_route.forward: conv+SiLU, gate/beta/QK normalization, state update/readout, gated RMSNorm; excludes input/output projections",
 "layer_boundary":"inclusive decoder layer1 including attention/projections, residual/norm and MoE",
 "receipt":json.loads((ROOT/".cache/torch_extensions/kda_decode_custom_20261202/receipt.json").read_text()),
 "source_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob("*.py")}}
TRACE.write_text("");CTRACE.write_text("")
def generate(name,B,arm,detail=False,tokens=None):
 if tokens is None:tokens=args.output_tokens
 set_control(name,B,arm,detail)
 rids=[f"decode_{args.seed}_{arm}_{n}" for n in range(B)]
 body={"rid":rids,"input_ids":[SOURCE]*B,"sampling_params":{"max_new_tokens":tokens,"temperature":0,"ignore_eos":True},"stream":True}
 req=urllib.request.Request(BASE+"/generate",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
 started=time.perf_counter_ns();first={};last={};events={}
 with urllib.request.urlopen(req,timeout=900) as response:
  for raw in response:
   if not raw.startswith(b"data:"):continue
   item=raw[5:].strip()
   if item==b"[DONE]":break
   event=json.loads(item);now=time.perf_counter_ns()
   if "error" in event:raise RuntimeError(str(event["error"]))
   rid=event["meta_info"]["id"]
   if event.get("output_ids"):
    first.setdefault(rid,now);last[rid]=now;events[rid]=event
 finished=time.perf_counter_ns();assert set(events)==set(rids),(events,rids)
 rows=[]
 for rid in rids:
  event=events[rid];info=event["meta_info"]
  assert info["completion_tokens"]==tokens and info.get("cached_tokens",0)==0,info
  rows.append({"rid":rid,"output_ids":event["output_ids"],"ttft_ms":(first[rid]-started)/1e6,
   "decode_ms":(last[rid]-first[rid])/1e6,"total_ms":(last[rid]-started)/1e6})
 order=sorted(rows,key=lambda x:x["total_ms"]);chosen=[order[B//2]] if B%2 else order[B//2-1:B//2+1]
 calls=[json.loads(l) for l in TRACE.read_text().splitlines() if l.strip()]
 calls=[x for x in calls if x["case"]==f"B{B}" and x["arm"]==arm]
 pre=[x for x in calls if x["mode"]=="EXTEND"];dec=[x for x in calls if x["mode"]=="DECODE"]
 assert sum(x["tokens"] for x in pre)==B*len(SOURCE),(B,pre)
 assert len(dec)==tokens-1 and all(x["batch_size"]==B and x["tokens"]==B for x in dec),(B,[(x["mode"],x["batch_size"],x["tokens"]) for x in calls])
 assert not any(x["mode"] not in ("EXTEND","DECODE") for x in calls)
 # All prefill forwards precede every pure decode forward.
 assert [x["mode"] for x in calls]==["EXTEND"]*len(pre)+["DECODE"]*len(dec)
 row={"B":B,"variant":name,"arm":arm,"requests":rows,"output_ids":[x["output_ids"] for x in rows],
  "coverage":{"prefill_tokens":[x["tokens"] for x in pre],"decode_batches":[x["batch_size"] for x in dec]},
  "metrics":{"prefill_kernel_ms":sum(x["operator_phase_ms"]["recurrence"] for x in pre),
   "prefill_layer_ms":sum(x["layer_ms"] for x in pre),
   "e2e_prefill_ms":statistics.mean(x["ttft_ms"] for x in chosen),
   "decode_kernel_ms":None,"decode_layer_ms":sum(x["layer_ms"] for x in dec),
   "e2e_decode_ms":statistics.mean(x["decode_ms"] for x in chosen),"e2e_total_ms":statistics.mean(x["total_ms"] for x in chosen)},
  "decode_operator_ms":sum(x["operator_wall_ms"] for x in dec),"cohort_wall_ms":(finished-started)/1e6,
 "decode_steps":len(dec),"workers":dec[0]["workers"],
  "workspace_counters_start":dec[0].get("decode_workspace_counters"),
  "workspace_counters_end":dec[-1].get("decode_workspace_counters")}
 if not arm.startswith("warm_") and row["workspace_counters_start"]!=row["workspace_counters_end"]:raise AssertionError("steady decode workspace growth")
 return row
set_control("Base",1,"startup");write(STATUS,status)
try:
 try:get("/get_model_info")
 except Exception:pass
 else:raise RuntimeError("Port30000 occupied")
 sglang_dir=Path(importlib.util.find_spec("sglang").origin).parent
 status["installed_sglang_sha256"]={}
 for rel,digest in PLAN["sglang_source_sha256"].items():
  actual=hashlib.sha256((sglang_dir/rel).read_bytes()).hexdigest()
  assert actual==digest,(rel,actual,digest)
  status["installed_sglang_sha256"][rel]=actual
 status["image_digest"]="sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503"
 sys.path.insert(0,str(ROOT/"research/kda_system"))
 from balanced_affinity import configure,verify
 cpus=configure(64)
 import torch
 torch.set_num_threads(64);torch.set_num_interop_threads(1);status["affinity"]=verify(64,cpus)
 # The affinity probe pins its caller to worker0; restore the launch mask.
 os.sched_setaffinity(0,cpus)
 status["launch_process_mask"]=sorted(os.sched_getaffinity(0))
 cmd=[sys.executable]+PLAN["original_command"][1:]
 cmd[cmd.index("--max-running-requests")+1]="32"
 # Admission reserves rows before forming prefill batches in this baseline.
 # Keep spare capacity so a 16-request cohort is admitted as one batch.
 cmd.extend(["--max-mamba-cache-size","32"])
 status["capacity_control"]={"max_running_requests":32,"max_mamba_cache_size":32,
  "maximum_measured_batch":16,"reason":"avoid default admission splitting B16 into B8/B8"}
 status["command"]=cmd;write(STATUS,status)
 env={**os.environ,"LD_PRELOAD":"","PYTHONPATH":str(HERE/"plugin"),
  "AMX_HEAD_ABLATION":"1","AMX_HEAD_ABLATION_CONTROL":str(CONTROL),"AMX_HEAD_ABLATION_TRACE":str(TRACE),
  "AMX_KDA_COOP_E2E":"1","AMX_KDA_AB_CONTROL":str(AB),"AMX_KDA_COOP_CONTROL":str(COOP),"AMX_KDA_COOP_TRACE":str(CTRACE),
  "AMX_MOE_DEFAULT_VARIANT":"candidate","AMX_MOE_WORKSPACE_MAX_TOKENS":"4096","AMX_COOP_MAX_PREFILL_TOKENS":"8192",
  "AMX_POOL_MAX_BYTES":str(2<<30),"SGLANG_CPU_OMP_THREADS_BIND":",".join(map(str,cpus)),
  "OPENBLAS_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1","SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION":"false","SGLANG_DIAG_BYPASS_HEALTH_GENERATE":"1"}
 for k in ("OMP_PLACES","OMP_PROC_BIND","OMP_WAIT_POLICY","AMX_DIAG_CONTROL","AMX_UNIFIED_TRACE",
  "MALLOC_MMAP_THRESHOLD_","MALLOC_TRIM_THRESHOLD_","AMX_MOE_VARIANT_CONTROL","AMX_POOL_SERVING","AMX_MOE_WORKSPACE_SERVING","AMX_FUSED_GATE_E2E"):env.pop(k,None)
 with LOG.open("w") as stream:server=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
 status["server_pid"]=server.pid;write(STATUS,status)
 deadline=time.monotonic()+900
 while True:
  if time.monotonic()>deadline:raise RuntimeError("startup readiness timeout")
  if server.poll() is not None:raise RuntimeError(f"startup exited {server.returncode}")
  try:
   info=get("/get_model_info");detail=get("/server_info");assert info["model_type"]=="kimi_linear"
   # HTTP becomes available before SGLang finishes its own warmup.
   if "The server is fired up and ready to roll!" not in LOG.read_text():
    time.sleep(3);continue
   break
  except Exception:
   if time.monotonic()>deadline:raise RuntimeError("startup timeout")
   time.sleep(3)
 status["server_info"]=detail;write(STATUS,status)
 names=("Base","FuseRow1")
 for B in args.batches:
  for warm_round in range(2):
   for name in names:
    arm=f"warm_{B}_{name}_{warm_round}"
    status.setdefault("warmups",[]).append(generate(name,B,arm,tokens=8))
    write(STATUS,status);print("WARMUP",B,name,warm_round,flush=True)
 schedule=[(B,rep) for B in args.batches for rep in range(args.rounds)]
 random.Random(args.seed+20261203).shuffle(schedule);status["schedule"]=schedule;write(STATUS,status)
 for B,rep in schedule:
  arms=[]
  for role,name in (("a","Base"),("c","FuseRow1"),("b","Base")):
   arm=f"B{B}_r{rep}_{role}";row=generate(name,B,arm);status["rows"].append(row);arms.append(arm);write(STATUS,status)
   print("DECODE_PAPER",args.seed,B,rep,role,row["decode_operator_ms"],row["metrics"]["decode_layer_ms"],flush=True)
  status["pairs"].append({"B":B,"round":rep,"arms":arms});write(STATUS,status)
 status["parity"]={str(B):all(x["output_ids"]==next(y["output_ids"] for y in status["rows"] if y["B"]==B)
  for x in status["rows"] if x["B"]==B) for B in args.batches}
 assert all(status["parity"].values()),status["parity"]
 status["complete"]=True;write(STATUS,status);print("SERVING_COMPLETE",DEST,flush=True)
except BaseException as e:
 status["error"]=repr(e);write(STATUS,status);raise
finally:
 if server is not None and server.poll() is None:
  os.killpg(server.pid,signal.SIGTERM)
  try:server.wait(timeout=45)
  except subprocess.TimeoutExpired:os.killpg(server.pid,signal.SIGKILL);server.wait()
