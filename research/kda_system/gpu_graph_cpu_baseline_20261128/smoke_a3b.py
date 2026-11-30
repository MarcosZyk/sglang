"""One A3B serving request that exercises prefill and decode on the baseline."""
from pathlib import Path
import datetime, fcntl, hashlib, importlib.util, json, os, signal, subprocess, sys, time
import urllib.request

assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
SOURCE=ROOT/"research/kda_system/gpu_graph_cpu_baseline_20261128"
CAMPAIGN=ROOT/"reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4"
PLAN=json.loads((CAMPAIGN/"plan.json").read_text())
PAYLOAD=json.loads((CAMPAIGN/"payload.json").read_text())
DEST=ROOT/"reports/kda_system/gpu_graph_cpu_baseline_20261128"/("a3b_smoke_"+datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
DEST.mkdir(parents=True,exist_ok=False)
LOG=DEST/"server.log"
TRACE=DEST/"trace.jsonl"
STATUS=DEST/"status.json"
BASE="http://127.0.0.1:30000"
server=None
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def get(path):
    with urllib.request.urlopen(BASE+path,timeout=5) as response: return json.load(response)
def save(record): STATUS.write_text(json.dumps(record,indent=2)+"\n")
record=dict(complete=False,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    baseline_build=json.loads((ROOT/".cache/torch_extensions/kda_gpu_graph_baseline_20261128/receipt.json").read_text()),
    port_build=json.loads((ROOT/"reports/kda_system/gpu_naive_port_v5_20261111/build.json").read_text()),
    model_revision=PLAN["model_revision"])
save(record)
try:
    with (ROOT/"reports/servegen_evaluation/.pipeline.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try: get("/get_model_info")
        except Exception: pass
        else: raise RuntimeError("Port 30000 occupied")
        sglang_dir=Path(importlib.util.find_spec("sglang").origin).parent
        for rel,digest in PLAN["sglang_source_sha256"].items():
            assert sha(sglang_dir/rel)==digest,rel
        sys.path.insert(0,str(ROOT/"research/kda_system"))
        from balanced_affinity import configure, verify
        cpus=configure(64)
        record["affinity"]=verify(64,cpus)
        os.sched_setaffinity(0,cpus)
        env={**os.environ,
            "LD_PRELOAD":"",
            "PYTHONPATH":str(SOURCE/"plugin"),
            "AMX_KDA_GPU_GRAPH_BASELINE":"1",
            "AMX_KDA_UNIFIED_PLUGIN":"0",
            "AMX_UNIFIED_SHADOW":"0",
            "AMX_UNIFIED_PROFILE":"0",
            "AMX_UNIFIED_TRACE":str(TRACE),
            "SGLANG_CPU_OMP_THREADS_BIND":",".join(map(str,cpus)),
            "OPENBLAS_NUM_THREADS":"1",
            "NUMEXPR_NUM_THREADS":"1",
            "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION":"false",
            "SGLANG_DIAG_BYPASS_HEALTH_GENERATE":"1",
        }
        for key in ("OMP_PLACES","OMP_PROC_BIND","OMP_WAIT_POLICY","AMX_DIAG_CONTROL",
                    "MALLOC_MMAP_THRESHOLD_","MALLOC_TRIM_THRESHOLD_"):
            env.pop(key,None)
        command=[sys.executable]+PLAN["original_command"][1:]
        record["command"]=command
        save(record)
        with LOG.open("w") as stream:
            server=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,
                                    stderr=subprocess.STDOUT,start_new_session=True)
        record["server_pid"]=server.pid
        save(record)
        deadline=time.monotonic()+900
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"Server exited during startup: {server.returncode}")
            try:
                info=get("/get_model_info")
                server_info=get("/server_info")
                assert info["model_type"]=="kimi_linear"
                assert server_info["device"]=="cpu"
                break
            except Exception:
                if time.monotonic()>deadline: raise RuntimeError("Server readiness timeout")
                time.sleep(5)
        # Startup health generation may continue briefly after readiness.
        time.sleep(10)
        trace_before=len(TRACE.read_text().splitlines()) if TRACE.exists() else 0
        case=next(x for x in PLAN["cases"] if x["case_id"]=="M_B1")
        name=case["requests"][0]
        body=dict(rid="gpu_graph_cpu_baseline_smoke",
            input_ids=PAYLOAD[name]["input_ids"],
            sampling_params=dict(max_new_tokens=2,temperature=0,ignore_eos=True),
            stream=True)
        request=urllib.request.Request(BASE+"/generate",
            data=json.dumps(body,separators=(",",":")).encode(),
            headers={"Content-Type":"application/json"})
        final=None
        with urllib.request.urlopen(request,timeout=900) as response:
            for raw in response:
                if not raw.startswith(b"data:"): continue
                event=raw[5:].strip()
                if event==b"[DONE]": break
                item=json.loads(event)
                if "error" in item: raise RuntimeError(str(item["error"]))
                final=item
        assert final is not None
        info=final["meta_info"]
        assert info["prompt_tokens"]==PAYLOAD[name]["input_tokens"]
        assert info["completion_tokens"]==2
        ids=final["output_ids"]
        assert len(ids)==2
        time.sleep(1)
        traces=[json.loads(x) for x in TRACE.read_text().splitlines() if x.strip()]
        observed=traces[trace_before:]
        prefill=[x for x in observed if x["mode"]=="EXTEND" and x["tokens"]==PAYLOAD[name]["input_tokens"]]
        decode=[x for x in observed if x["mode"]=="DECODE"]
        assert len(prefill)==1 and len(decode)==1,[(x["mode"],x["tokens"],x["operator_calls"]) for x in observed]
        assert all(x["operator_calls"]>0 and len(x["layer_ids"])==x["operator_calls"] for x in prefill+decode)
        record.update(complete=True,finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            request=name,prompt_tokens=info["prompt_tokens"],output_ids=ids,
            output_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            prefill_calls=[x["operator_calls"] for x in prefill],
            decode_calls=[x["operator_calls"] for x in decode],
            trace_records=len(traces))
        save(record)
        print("GPU_GRAPH_CPU_BASELINE_A3B_SMOKE_COMPLETE",json.dumps(
            {k:record[k] for k in ("output_ids","prefill_calls","decode_calls")}),flush=True)
except BaseException as error:
    record["error"]=repr(error)
    save(record)
    raise
finally:
    if server is not None and server.poll() is None:
        os.killpg(server.pid,signal.SIGTERM)
        try: server.wait(timeout=45)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid,signal.SIGKILL)
            server.wait()
