"""Stream normal A3B chat completions with the current KDA+MoE CPU baseline."""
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
HERE = ROOT / "research/kda_system/moe_workspace_20261129"
PLUGIN = HERE / "serving_plugin"
CAMPAIGN = ROOT / "reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4"
PLAN = json.loads((CAMPAIGN / "plan.json").read_text())
DEST = ROOT / "reports/kda_system/moe_workspace_20261129" / (
    "a3b_text_" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
)
DEST.mkdir(parents=True, exist_ok=False)
CONTROL = DEST / "control.json"
STATUS = DEST / "status.json"
LOG = DEST / "server.log"
BASE_URL = "http://127.0.0.1:30000"
PROMPTS = (
    ("zh_algorithm", "请用两三句话解释什么是快速排序，并给出平均时间复杂度。"),
    ("en_science", "In two concise sentences, explain why the sky appears blue."),
    ("zh_grounding", "请只回答这句话中的颜色：桌上有一个红色杯子。杯子是什么颜色？"),
)
SERVER = None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def get(path):
    with urllib.request.urlopen(BASE_URL + path, timeout=5) as response:
        return json.load(response)


def chat(case, prompt, variant):
    write_json(CONTROL, dict(case=case, variant=variant, phase="text_validation"))
    body = dict(
        model="kimi-linear-48b-a3b",
        messages=[dict(role="user", content=prompt)],
        temperature=0,
        max_tokens=96,
        stream=True,
    )
    request = urllib.request.Request(
        BASE_URL + "/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter_ns()
    content_parts, reasoning_parts, chunk_times = [], [], []
    finish_reason = None
    usage = None
    with urllib.request.urlopen(request, timeout=900) as response:
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            event = raw[5:].strip()
            if event == b"[DONE]":
                break
            item = json.loads(event)
            if "error" in item:
                raise RuntimeError(str(item["error"]))
            if item.get("usage") is not None:
                usage = item["usage"]
            for choice in item.get("choices", ()):
                delta = choice.get("delta", {})
                content = delta.get("content") or ""
                reasoning = delta.get("reasoning_content") or ""
                if content or reasoning:
                    chunk_times.append((time.perf_counter_ns() - started) / 1e6)
                if content:
                    content_parts.append(content)
                if reasoning:
                    reasoning_parts.append(reasoning)
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
    elapsed_ms = (time.perf_counter_ns() - started) / 1e6
    gaps = [b - a for a, b in zip(chunk_times, chunk_times[1:])]
    return dict(
        case=case, prompt=prompt, variant=variant,
        content="".join(content_parts), reasoning="".join(reasoning_parts),
        finish_reason=finish_reason, usage=usage,
        stream_chunks=len(chunk_times),
        ttft_ms=chunk_times[0] if chunk_times else None,
        max_inter_chunk_gap_ms=max(gaps) if gaps else None,
        elapsed_ms=elapsed_ms,
    )


source_paths = [
    HERE / "runtime.py", HERE / "serving_plugin/sitecustomize.py",
    HERE / "run_text_quality.py",
    ROOT / "research/kda_system/gpu_graph_cpu_baseline_20261128/unified_runtime_baseline.py",
]
status = dict(
    complete=False,
    started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    model_revision=PLAN["model_revision"],
    image_digest="sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503",
    source_sha256={str(p.relative_to(ROOT)): sha(p) for p in source_paths},
    prompts=[dict(case=case, prompt=prompt) for case, prompt in PROMPTS],
    rows=[],
)
write_json(STATUS, status)
write_json(CONTROL, dict(case="startup", variant="baseline", phase="startup"))
try:
    with (ROOT / "reports/servegen_evaluation/.pipeline.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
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
        command = [sys.executable] + PLAN["original_command"][1:]
        status["command"] = command
        env = {
            **os.environ,
            "LD_PRELOAD": "",
            "PYTHONPATH": str(PLUGIN),
            "AMX_MOE_WORKSPACE_SERVING": "1",
            "AMX_MOE_VARIANT_CONTROL": str(CONTROL),
            "AMX_MOE_WORKSPACE_MAX_TOKENS": "4096",
            "AMX_UNIFIED_SHADOW": "0",
            "AMX_UNIFIED_PROFILE": "0",
            "SGLANG_CPU_OMP_THREADS_BIND": ",".join(map(str, cpus)),
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "false",
            "SGLANG_DIAG_BYPASS_HEALTH_GENERATE": "1",
        }
        for key in (
            "OMP_PLACES", "OMP_PROC_BIND", "OMP_WAIT_POLICY",
            "AMX_DIAG_CONTROL", "AMX_UNIFIED_TRACE",
            "MALLOC_MMAP_THRESHOLD_", "MALLOC_TRIM_THRESHOLD_",
        ):
            env.pop(key, None)
        with LOG.open("w") as stream:
            SERVER = subprocess.Popen(
                command, cwd=ROOT, env=env, stdout=stream,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
        status["server_pid"] = SERVER.pid
        write_json(STATUS, status)
        deadline = time.monotonic() + 900
        while True:
            if SERVER.poll() is not None:
                raise RuntimeError(f"Server exited during startup: {SERVER.returncode}")
            try:
                info = get("/get_model_info")
                server_info = get("/server_info")
                assert info["model_type"] == "kimi_linear"
                assert server_info["device"] == "cpu"
                assert server_info["disable_radix_cache"]
                break
            except Exception:
                if time.monotonic() > deadline:
                    raise RuntimeError("Server readiness timeout")
                time.sleep(5)
        status["ready_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        write_json(STATUS, status)
        time.sleep(10)
        for case, prompt in PROMPTS:
            for variant in ("baseline", "candidate"):
                status["active"] = dict(case=case, variant=variant)
                write_json(STATUS, status)
                row = chat(case, prompt, variant)
                status["rows"].append(row)
                write_json(STATUS, status)
                print("A3B_TEXT", case, variant, repr(row["content"][:180]),
                      row["finish_reason"], flush=True)
            pair = status["rows"][-2:]
            assert pair[0]["content"] == pair[1]["content"], (case, pair)
            assert pair[0]["reasoning"] == pair[1]["reasoning"], (case, pair)
        status["complete"] = True
        status["active"] = None
        status["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        write_json(STATUS, status)
except BaseException as error:
    status["error"] = repr(error)
    write_json(STATUS, status)
    raise
finally:
    if SERVER is not None and SERVER.poll() is None:
        os.killpg(SERVER.pid, signal.SIGTERM)
        try:
            SERVER.wait(timeout=45)
        except subprocess.TimeoutExpired:
            os.killpg(SERVER.pid, signal.SIGKILL)
            SERVER.wait()
print("A3B_TEXT_COMPLETE", DEST, flush=True)
