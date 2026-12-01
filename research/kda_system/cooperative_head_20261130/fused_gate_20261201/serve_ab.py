"""A3B full-operator A/B: team W8 vs fused gate, one real 4K request."""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import random
import signal
import subprocess
import sys
import time
import urllib.request

assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
HERE=Path(__file__).resolve().parent
CAMPAIGN=ROOT/"reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4"
PLAN=json.loads((CAMPAIGN/"plan.json").read_text())
PAYLOAD=json.loads((CAMPAIGN/"payload.json").read_text())
CASE=next(x for x in PLAN["cases"] if x["case_id"]=="L_B1")
IDS=PAYLOAD[CASE["requests"][0]]["input_ids"][:4096]
assert len(IDS)==4096
parser=argparse.ArgumentParser()
parser.add_argument("--seed",type=int,required=True)
args=parser.parse_args()
DEST=ROOT/"reports/kda_system/cooperative_head_20261130/fused_gate_20261201"/(f"serving_seed_{args.seed}_" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
DEST.mkdir(parents=True,exist_ok=False)
STATUS=DEST/"status.json"
LOG=DEST/"server.log"
TRACE=DEST/"layer_trace.jsonl"
COOP_TRACE=DEST/"coop_trace.jsonl"
AB_CONTROL=DEST/"ab_control.json"
COOP_CONTROL=DEST/"coop_control.json"
CONTROL=DEST/"fused_control.json"
BASE="http://127.0.0.1:30000"
server=None
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path,obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n")
    tmp.replace(path)
def get(path):
    with urllib.request.urlopen(BASE+path,timeout=5) as r:
        return json.load(r)
def generate(variant,phase,ids,output_tokens):
    rid=f"fused_gate_{args.seed}_{phase}_{variant}_{len(ids)}"
    body={
        "rid":[rid],"input_ids":[ids],
        "sampling_params":{"max_new_tokens":output_tokens,"temperature":0,
                           "ignore_eos":True},
        "stream":True,
    }
    req=urllib.request.Request(BASE+"/generate",
        data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    started=time.perf_counter_ns()
    first=None
    events=[]
    with urllib.request.urlopen(req,timeout=900) as r:
        for raw in r:
            if not raw.startswith(b"data:"):
                continue
            item=raw[5:].strip()
            if item==b"[DONE]":
                break
            event=json.loads(item)
            if "error" in event:
                raise RuntimeError(str(event["error"]))
            events.append(event)
            if first is None and event.get("output_ids"):
                first=time.perf_counter_ns()
    finished=time.perf_counter_ns()
    assert events and first is not None
    final=events[-1]
    info=final["meta_info"]
    assert info["id"]==rid and info["prompt_tokens"]==len(ids),info
    assert info["completion_tokens"]==output_tokens and info.get("cached_tokens",0)==0,info
    assert len(final["output_ids"])==output_tokens
    return {"variant":variant,"phase":phase,"input_tokens":len(ids),
            "completion_tokens":output_tokens,"output_ids":final["output_ids"],
            "text":final.get("text"),"ttft_ms":(first-started)/1e6,
            "decode_ms":(finished-first)/1e6,"total_ms":(finished-started)/1e6,
            "stream_events":len(events)}
status={
    "complete":False,"seed":args.seed,
    "started_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "model_revision":PLAN["model_revision"],
    "image_digest":"sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503",
    "source_sha256":{str(p.relative_to(ROOT)):sha(p) for p in (
        HERE/"serve_ab.py",HERE/"runtime_fused.py",
        HERE/"serving_plugin/sitecustomize.py",HERE/"build_fused_graph.py",
        HERE/"fused_prepare.inc")},
    "rows":[],"warmups":[],"warmup_input_tokens":4096,
}
write_json(STATUS,status)
write_json(AB_CONTROL,{"variant":"amx"})
write_json(COOP_CONTROL,{"variant":"amx","case":"fused_ab","phase":"startup"})
write_json(CONTROL,{"variant":"team_a","case":"fused_ab","phase":"startup"})
TRACE.write_text("")
COOP_TRACE.write_text("")
try:
    try:
        get("/get_model_info")
    except Exception:
        pass
    else:
        raise RuntimeError("Port 30000 occupied")
    sglang_dir=Path(importlib.util.find_spec("sglang").origin).parent
    for rel,digest in PLAN["sglang_source_sha256"].items():
        assert sha(sglang_dir/rel)==digest,rel
    sys.path.insert(0,str(ROOT/"research/kda_system"))
    from balanced_affinity import configure,verify
    cpus=configure(64)
    import torch
    torch.set_num_threads(64)
    torch.set_num_interop_threads(1)
    status["launch_affinity"]=verify(64,cpus)
    os.sched_setaffinity(0,cpus)
    assert set(os.sched_getaffinity(0))==set(cpus)
    command=[sys.executable]+PLAN["original_command"][1:]
    status["command"]=command
    write_json(STATUS,status)
    env={
        **os.environ,"LD_PRELOAD":"","PYTHONPATH":str(HERE/"serving_plugin"),
        "AMX_FUSED_GATE_E2E":"1","AMX_FUSED_GATE_CONTROL":str(CONTROL),
        "AMX_FUSED_GATE_ROUTE_TRACE":str(TRACE),
        "AMX_KDA_COOP_E2E":"1","AMX_KDA_AB_CONTROL":str(AB_CONTROL),
        "AMX_KDA_COOP_CONTROL":str(COOP_CONTROL),
        "AMX_KDA_COOP_TRACE":str(COOP_TRACE),
        "AMX_MOE_DEFAULT_VARIANT":"candidate",
        "AMX_MOE_WORKSPACE_MAX_TOKENS":"4096",
        "AMX_COOP_MAX_PREFILL_TOKENS":"8192",
        "AMX_POOL_MAX_BYTES":str(2<<30),
        "SGLANG_CPU_OMP_THREADS_BIND":",".join(map(str,cpus)),
        "OPENBLAS_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1",
        "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION":"false",
        "SGLANG_DIAG_BYPASS_HEALTH_GENERATE":"1",
    }
    for key in ("OMP_PLACES","OMP_PROC_BIND","OMP_WAIT_POLICY",
                "AMX_DIAG_CONTROL","AMX_UNIFIED_TRACE",
                "MALLOC_MMAP_THRESHOLD_","MALLOC_TRIM_THRESHOLD_",
                "AMX_MOE_VARIANT_CONTROL","AMX_POOL_SERVING",
                "AMX_MOE_WORKSPACE_SERVING"):
        env.pop(key,None)
    with LOG.open("w") as stream:
        server=subprocess.Popen(command,cwd=ROOT,env=env,
            stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    status["server_pid"]=server.pid
    write_json(STATUS,status)
    deadline=time.monotonic()+900
    while True:
        if server.poll() is not None:
            raise RuntimeError(f"Server exited during startup: {server.returncode}")
        try:
            info=get("/get_model_info")
            detail=get("/server_info")
            assert info["model_type"]=="kimi_linear"
            assert detail["device"]=="cpu" and detail["disable_radix_cache"]
            break
        except Exception:
            if time.monotonic()>deadline:
                raise RuntimeError("Server readiness timeout")
            time.sleep(5)
    time.sleep(10)
    for variant in ("team_a","fused"):
        write_json(CONTROL,{"variant":variant,"case":"warmup","phase":"warmup"})
        row=generate(variant,"warmup",IDS,2)
        status["warmups"].append(row)
        write_json(STATUS,status)
    order=["team_a","fused","team_b"]
    random.Random(args.seed).shuffle(order)
    status["order"]=order
    for variant in order:
        write_json(CONTROL,{"variant":variant,"case":"L4096_B1","phase":"measurement"})
        row=generate(variant,"measurement",IDS,32)
        status["rows"].append(row)
        write_json(STATUS,status)
        print("FUSED_GATE_SERVE_AB",args.seed,variant,
              row["ttft_ms"],row["total_ms"],row["output_ids"][:8],flush=True)
    rows={r["variant"]:r for r in status["rows"]}
    assert set(rows)=={"team_a","team_b","fused"}
    status["output_parity"]={
        "team_a_vs_team_b":rows["team_a"]["output_ids"]==rows["team_b"]["output_ids"],
        "team_a_vs_fused":rows["team_a"]["output_ids"]==rows["fused"]["output_ids"],
    }
    trace=[json.loads(line) for line in TRACE.read_text().splitlines() if line.strip()]
    coverage={}
    for variant in order:
        rel=[r for r in trace if r["variant"]==variant and r["phase"]=="measurement"]
        prefill=[r for r in rel if r["mode"]=="EXTEND"]
        decode=[r for r in rel if r["mode"]=="DECODE"]
        coverage[variant]={
            "prefill_layer_calls":len(prefill),
            "prefill_tokens":[r["tokens"] for r in prefill],
            "decode_layer_calls":len(decode),
            "core_variants":sorted({r["core_variant"] for r in rel}),
            "prefill_operator_ms":sum(r["operator_ms"] for r in prefill),
            "prefill_layer_ms":sum(r["layer_ms"] for r in prefill),
            "decode_operator_ms":sum(r["operator_ms"] for r in decode),
            "decode_layer_ms":sum(r["layer_ms"] for r in decode),
        }
        assert len(prefill)==1 and prefill[0]["tokens"]==4096,(variant,coverage[variant])
        assert len(decode)>=1,(variant,coverage[variant])
    status["coverage"]=coverage
    assert all(status["output_parity"].values()),status["output_parity"]
    status["complete"]=True
    status["finished_utc"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
    write_json(STATUS,status)
    print("FUSED_GATE_SERVING_AB_COMPLETE",DEST,flush=True)
except BaseException as error:
    status["error"]=repr(error)
    write_json(STATUS,status)
    raise
finally:
    if server is not None and server.poll() is None:
        os.killpg(server.pid,signal.SIGTERM)
        try:
            server.wait(timeout=45)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid,signal.SIGKILL)
            server.wait()
