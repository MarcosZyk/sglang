"""A3B short/long chat and token-ID correctness, default vs bounded pool."""
from pathlib import Path
import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
HERE = ROOT / "research/kda_system/allocator_reuse_20261129"
MOE = ROOT / "research/kda_system/moe_workspace_20261129"
BASE = ROOT / "research/kda_system/gpu_graph_cpu_baseline_20261128"
CAMPAIGN = ROOT / "reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4"
PLAN = json.loads((CAMPAIGN / "plan.json").read_text())
PAYLOAD = json.loads((CAMPAIGN / "payload.json").read_text())
CASE = next(x for x in PLAN["cases"] if x["case_id"] == "L_B1")
SOURCE_IDS = PAYLOAD[CASE["requests"][0]]["input_ids"]
assert len(SOURCE_IDS) == 6843
BLOCK = "材料记录：这段文字只用于测试长上下文推理。服务器会先处理输入，再逐个生成输出；记录中的地点、日期和人物均无特殊含义。"
LONG_BODY = BLOCK * 200
CHAT_CASES = (
    ("short_grounding", "桌上有一个红色杯子。杯子是什么颜色？请只回答颜色。", 64),
    ("short_explanation", "请用两三句话解释快速排序，并写出它的平均时间复杂度。", 128),
    ("long_recall", "请阅读材料。\n" + LONG_BODY + "\n最后一条记录：实验代号是蓝色彗星-731。问题：实验代号是什么？请只回答代号。", 96),
    ("long_summary", "请阅读材料。\n" + LONG_BODY + "\n最后一条记录：实验代号是蓝色彗星-731。请用两句自然中文概括服务器的执行流程，并给出实验代号。", 160),
)
GEN_CASES = (("short_ids_128", SOURCE_IDS[:128]), ("long_ids_6843", SOURCE_IDS))
DEST = ROOT / "reports/kda_system/a3b_allocator_pool_20261129" / (
    "e2e_correctness_" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
)
DEST.mkdir(parents=True, exist_ok=False)
LOCK = ROOT / "reports/servegen_evaluation/.pipeline.lock"
URL = "http://127.0.0.1:30000"

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)

def get(path):
    with urllib.request.urlopen(URL + path, timeout=5) as response:
        return json.load(response)

def stream_request(path, body):
    request = urllib.request.Request(
        URL + path, data=json.dumps(body, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter_ns()
    events = []
    with urllib.request.urlopen(request, timeout=900) as response:
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            event = raw[5:].strip()
            if event == b"[DONE]":
                break
            parsed = json.loads(event)
            if "error" in parsed:
                raise RuntimeError(str(parsed["error"]))
            events.append(parsed)
    assert events
    return events, (time.perf_counter_ns() - started) / 1e6

def chat(name, prompt, limit, mode):
    events, elapsed = stream_request("/v1/chat/completions", {
        "model": "kimi-linear-48b-a3b",
        "messages": [{"role":"user", "content":prompt}],
        "temperature":0, "max_tokens":limit, "stream":True,
    })
    content, reasoning = [], []
    finish = None
    for event in events:
        for choice in event.get("choices", []):
            delta = choice.get("delta", {})
            content.append(delta.get("content") or "")
            reasoning.append(delta.get("reasoning_content") or "")
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    output = {
        "kind":"chat", "case":name, "mode":mode,
        "content":"".join(content), "reasoning":"".join(reasoning),
        "finish_reason":finish, "stream_events":len(events),
        "elapsed_ms":elapsed, "prompt_chars":len(prompt), "max_tokens":limit,
    }
    assert output["content"] or output["reasoning"], output
    assert output["finish_reason"] in ("stop", "length"), output
    return output

def generate(name, input_ids, mode):
    rid = f"correctness_{mode}_{name}"
    events, elapsed = stream_request("/generate", {
        "rid":[rid], "input_ids":[input_ids],
        "sampling_params":{"max_new_tokens":64, "temperature":0, "ignore_eos":True},
        "stream":True,
    })
    final = events[-1]
    info = final["meta_info"]
    assert info["id"] == rid
    assert info["prompt_tokens"] == len(input_ids)
    assert info["completion_tokens"] == 64
    assert info.get("cached_tokens", 0) == 0
    assert len(final["output_ids"]) == 64
    return {
        "kind":"generate", "case":name, "mode":mode,
        "input_tokens":len(input_ids), "output_ids":final["output_ids"],
        "completion_tokens":info["completion_tokens"],
        "stream_events":len(events), "elapsed_ms":elapsed,
    }

source_paths = [
    HERE/"run_e2e_correctness.py", HERE/"cpu_pool.cpp", HERE/"plan.json",
    HERE/"pool_plugin/sitecustomize.py", HERE/"pool_plugin/pool_runtime.py",
    HERE/"pool_plugin/serving_runtime.py", MOE/"serving_plugin/sitecustomize.py",
    MOE/"runtime.py", BASE/"unified_runtime_baseline.py",
    BASE/"kda_gpu_graph_baseline.cpp",
]
status = {
    "complete":False, "started_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "model_revision":PLAN["model_revision"],
    "image_digest":"sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503",
    "source_sha256":{str(p.relative_to(ROOT)):sha(p) for p in source_paths},
    "pool_binary_sha256":sha(ROOT/".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so"),
    "moe_binary_sha256":sha(ROOT/".cache/moe_workspace_20261129/build/sgl_moe_workspace_20261129.so"),
    "long_prompt_blocks":200,
    "long_prompt_token_calibration":6632,
    "chat_prompt_sha256":{name:hashlib.sha256(prompt.encode()).hexdigest() for name,prompt,_ in CHAT_CASES},
    "direct_input_sha256":{name:hashlib.sha256(json.dumps(ids,separators=(',', ':')).encode()).hexdigest() for name,ids in GEN_CASES},
    "cases":[], "runs":[],
}
write_json(DEST/"status.json",status)

with LOCK.open("a+") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        try:
            get("/get_model_info")
        except Exception:
            pass
        else:
            raise RuntimeError("Port 30000 is occupied")
        sglang_dir = Path(importlib.util.find_spec("sglang").origin).parent
        for rel,digest in PLAN["sglang_source_sha256"].items():
            assert sha(sglang_dir/rel) == digest,rel
        sys.path.insert(0,str(ROOT/"research/kda_system"))
        from balanced_affinity import configure,verify
        cpus = configure(64)
        import torch
        torch.set_num_threads(64)
        torch.set_num_interop_threads(1)
        status["launch_affinity"] = verify(64,cpus)
        os.sched_setaffinity(0,cpus)
        command=[sys.executable]+PLAN["original_command"][1:]
        status["command"]=command
        write_json(DEST/"status.json",status)
        for mode in ("default","pool"):
            run_dir=DEST/mode
            run_dir.mkdir()
            log=run_dir/"server.log"
            plugin=(MOE/"serving_plugin") if mode=="default" else (HERE/"pool_plugin")
            env={
                **os.environ, "LD_PRELOAD":"", "PYTHONPATH":str(plugin),
                "AMX_MOE_WORKSPACE_MAX_TOKENS":"4096",
                "AMX_MOE_DEFAULT_VARIANT":"candidate",
                "AMX_UNIFIED_SHADOW":"0", "AMX_UNIFIED_PROFILE":"0",
                "SGLANG_CPU_OMP_THREADS_BIND":",".join(map(str,cpus)),
                "OPENBLAS_NUM_THREADS":"1", "NUMEXPR_NUM_THREADS":"1",
                "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION":"false",
                "SGLANG_DIAG_BYPASS_HEALTH_GENERATE":"1",
            }
            for key in ("OMP_PLACES","OMP_PROC_BIND","OMP_WAIT_POLICY",
                        "AMX_DIAG_CONTROL","AMX_UNIFIED_TRACE",
                        "MALLOC_MMAP_THRESHOLD_","MALLOC_TRIM_THRESHOLD_",
                        "AMX_POOL_PROFILE","AMX_MOE_WORKSPACE_PROFILE",
                        "AMX_MOE_VARIANT_CONTROL"):
                env.pop(key,None)
            if mode=="default":
                env["AMX_MOE_WORKSPACE_SERVING"]="1"
                env.pop("AMX_POOL_SERVING",None)
            else:
                env.pop("AMX_MOE_WORKSPACE_SERVING",None)
                env["AMX_POOL_SERVING"]="1"
                env["AMX_POOL_PLAN_FILE"]=str(HERE/"plan.json")
                env["AMX_POOL_MAX_BYTES"]=str(2<<30)
            run={"mode":mode,"complete":False,"rows":[]}
            status["runs"].append(run)
            status["active"]={"mode":mode,"phase":"startup"}
            write_json(DEST/"status.json",status)
            server=None
            try:
                with log.open("w") as output:
                    server=subprocess.Popen(command,cwd=ROOT,env=env,stdout=output,
                                            stderr=subprocess.STDOUT,start_new_session=True)
                run["server_pid"]=server.pid
                deadline=time.monotonic()+900
                while True:
                    if server.poll() is not None:
                        raise RuntimeError(f"Server exited during {mode} startup: {server.returncode}")
                    try:
                        info=get("/get_model_info")
                        server_info=get("/server_info")
                        assert info["model_type"]=="kimi_linear"
                        assert server_info["device"]=="cpu"
                        assert server_info["disable_radix_cache"]
                        break
                    except Exception:
                        if time.monotonic()>deadline:
                            raise RuntimeError(f"{mode} readiness timeout")
                        time.sleep(5)
                run["ready_utc"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
                write_json(DEST/"status.json",status)
                time.sleep(10)
                for name,prompt,limit in CHAT_CASES:
                    status["active"]={"mode":mode,"kind":"chat","case":name}
                    write_json(DEST/"status.json",status)
                    row=chat(name,prompt,limit,mode)
                    run["rows"].append(row)
                    status["cases"].append(row)
                    write_json(DEST/"status.json",status)
                    print("A3B_CHAT",mode,name,repr(row["content"][:180]),row["finish_reason"],flush=True)
                for name,ids in GEN_CASES:
                    status["active"]={"mode":mode,"kind":"generate","case":name}
                    write_json(DEST/"status.json",status)
                    row=generate(name,ids,mode)
                    run["rows"].append(row)
                    status["cases"].append(row)
                    write_json(DEST/"status.json",status)
                    print("A3B_IDS",mode,name,row["output_ids"][:8],row["completion_tokens"],flush=True)
                run["complete"]=True
                write_json(DEST/"status.json",status)
            finally:
                if server is not None and server.poll() is None:
                    os.killpg(server.pid,signal.SIGTERM)
                    try:
                        server.wait(timeout=45)
                    except subprocess.TimeoutExpired:
                        os.killpg(server.pid,signal.SIGKILL)
                        server.wait()
        groups = {}
        for row in status["cases"]:
            groups.setdefault((row["kind"],row["case"]),{})[row["mode"]]=row
        assert len(groups)==len(CHAT_CASES)+len(GEN_CASES)
        for (kind,name),pair in groups.items():
            assert set(pair)=={"default","pool"}
            if kind=="chat":
                assert pair["default"]["content"]==pair["pool"]["content"],(name,pair)
                assert pair["default"]["reasoning"]==pair["pool"]["reasoning"],(name,pair)
                assert pair["default"]["finish_reason"]==pair["pool"]["finish_reason"],name
            else:
                assert pair["default"]["output_ids"]==pair["pool"]["output_ids"],name
        status["parity_passed"]=True
        status["complete"]=True
        status["active"]=None
        status["finished_utc"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
        write_json(DEST/"status.json",status)
    except BaseException as error:
        status["error"]=repr(error)
        write_json(DEST/"status.json",status)
        raise
print("A3B_E2E_CORRECTNESS_COMPLETE",DEST,flush=True)
