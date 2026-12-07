"""Capture A3B 4096-token raw gate/beta and post-convolution Q/K/V in Docker."""
from pathlib import Path
import datetime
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
HERE = Path(__file__).resolve().parent
CAMPAIGN = ROOT / "reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4"
PLAN = json.loads((CAMPAIGN / "plan.json").read_text())
PAYLOAD = json.loads((CAMPAIGN / "payload.json").read_text())
CASE = next(x for x in PLAN["cases"] if x["case_id"] == "L_B1")
IDS = PAYLOAD[CASE["requests"][0]]["input_ids"][:4096]
assert len(IDS) == 4096
DEST = ROOT / "reports/kda_system/cooperative_head_20261130/fused_gate_20261201" / (
    "capture_" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
DEST.mkdir(parents=True, exist_ok=False)
TRACE = DEST / "raw_a3b_layer1_4096.pt"
STATUS = DEST / "status.json"
LOG = DEST / "server.log"
AB_CONTROL = DEST / "ab_control.json"
CONTROL = DEST / "coop_control.json"
ROUTE_TRACE = DEST / "route.jsonl"
BASE = "http://127.0.0.1:30000"
server = None

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)

def get(path):
    with urllib.request.urlopen(BASE + path, timeout=5) as r:
        return json.load(r)

def generate():
    body = {
        "rid": ["fused_gate_capture_4096"],
        "input_ids": [IDS],
        "sampling_params": {"max_new_tokens": 1, "temperature": 0, "ignore_eos": True},
        "stream": True,
    }
    req = urllib.request.Request(
        BASE + "/generate", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    events = []
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            if not raw.startswith(b"data:"):
                continue
            item = raw[5:].strip()
            if item == b"[DONE]":
                break
            event = json.loads(item)
            if "error" in event:
                raise RuntimeError(str(event["error"]))
            events.append(event)
    assert events
    final = events[-1]
    assert final["meta_info"]["prompt_tokens"] == 4096, final["meta_info"]
    assert final["meta_info"]["completion_tokens"] == 1, final["meta_info"]
    return final["output_ids"]

status = {
    "complete": False,
    "model_revision": PLAN["model_revision"],
    "capture_script_sha256": sha(__file__),
    "plugin_sha256": sha(HERE / "capture_plugin/sitecustomize.py"),
    "input_tokens": len(IDS),
    "source_ids_sha256": hashlib.sha256(json.dumps(IDS).encode()).hexdigest(),
}
write_json(STATUS, status)
write_json(AB_CONTROL, {"variant": "amx"})
write_json(CONTROL, {"variant": "amx", "case": "capture", "phase": "capture"})
ROUTE_TRACE.write_text("")
try:
    try:
        get("/get_model_info")
    except Exception:
        pass
    else:
        raise RuntimeError("Port 30000 is occupied")
    sglang_dir = Path(importlib.util.find_spec("sglang").origin).parent
    for rel, digest in PLAN["sglang_source_sha256"].items():
        assert sha(sglang_dir / rel) == digest, rel
    sys.path.insert(0, str(ROOT / "research/kda_system"))
    from balanced_affinity import configure, verify
    cpus = configure(64)
    import torch
    torch.set_num_threads(64)
    torch.set_num_interop_threads(1)
    status["launch_affinity"] = verify(64, cpus)
    os.sched_setaffinity(0, cpus)
    assert set(os.sched_getaffinity(0)) == set(cpus)
    command = [sys.executable] + PLAN["original_command"][1:]
    status["command"] = command
    write_json(STATUS, status)
    env = {
        **os.environ, "LD_PRELOAD": "", "PYTHONPATH": str(HERE / "capture_plugin"),
        "AMX_FUSED_GATE_CAPTURE": "1",
        "AMX_FUSED_GATE_CAPTURE_FILE": str(TRACE),
        "AMX_KDA_COOP_E2E": "1",
        "AMX_KDA_AB_CONTROL": str(AB_CONTROL),
        "AMX_KDA_COOP_CONTROL": str(CONTROL),
        "AMX_KDA_COOP_TRACE": str(ROUTE_TRACE),
        "AMX_MOE_DEFAULT_VARIANT": "candidate",
        "AMX_MOE_WORKSPACE_MAX_TOKENS": "4096",
        "AMX_COOP_MAX_PREFILL_TOKENS": "8192",
        "AMX_POOL_MAX_BYTES": str(2 << 30),
        "SGLANG_CPU_OMP_THREADS_BIND": ",".join(map(str, cpus)),
        "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
        "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "false",
        "SGLANG_DIAG_BYPASS_HEALTH_GENERATE": "1",
    }
    for key in ("OMP_PLACES", "OMP_PROC_BIND", "OMP_WAIT_POLICY",
                "AMX_DIAG_CONTROL", "AMX_UNIFIED_TRACE",
                "MALLOC_MMAP_THRESHOLD_", "MALLOC_TRIM_THRESHOLD_",
                "AMX_MOE_VARIANT_CONTROL", "AMX_POOL_SERVING",
                "AMX_MOE_WORKSPACE_SERVING"):
        env.pop(key, None)
    with LOG.open("w") as stream:
        server = subprocess.Popen(command, cwd=ROOT, env=env,
                                  stdout=stream, stderr=subprocess.STDOUT,
                                  start_new_session=True)
    status["server_pid"] = server.pid
    write_json(STATUS, status)
    deadline = time.monotonic() + 900
    while True:
        if server.poll() is not None:
            raise RuntimeError(f"Server exited during startup: {server.returncode}")
        try:
            info = get("/get_model_info")
            detail = get("/server_info")
            assert info["model_type"] == "kimi_linear"
            assert detail["device"] == "cpu"
            assert detail["disable_radix_cache"]
            break
        except Exception:
            if time.monotonic() > deadline:
                raise RuntimeError("Server readiness timeout")
            time.sleep(5)
    time.sleep(10)
    status["output_ids"] = generate()
    assert TRACE.exists(), "4K layer trace was not captured"
    trace = torch.load(TRACE, map_location="cpu", weights_only=False)
    assert trace["tokens"] == 4096 and trace["heads"] == 32
    assert trace["layer_idx"] == 1
    assert len(status["output_ids"]) == 1
    status["trace_sha256"] = sha(TRACE)
    status["trace_bytes"] = TRACE.stat().st_size
    status["tensors"] = {
        k: {"shape": list(v.shape), "dtype": str(v.dtype), "stride": list(v.stride())}
        for k, v in trace.items() if isinstance(v, torch.Tensor)}
    status["complete"] = True
    write_json(STATUS, status)
    print("FUSED_GATE_A3B_CAPTURE_COMPLETE", DEST, flush=True)
except BaseException as error:
    status["error"] = repr(error)
    write_json(STATUS, status)
    raise
finally:
    if server is not None and server.poll() is None:
        os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(timeout=45)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()
