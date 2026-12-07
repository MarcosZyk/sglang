"""Diagnostic selected-layer prefill timing for all six frozen A3B serving workloads.

Runs only inside Docker. Profiled timings are explanatory and are not the
unprofiled latency result from the frozen 54-cohort campaign.
"""
from pathlib import Path
import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
SOURCE = ROOT / "reports/kda_system/serving_layer_ablation_20261126/a3b_e2e_v2"
DEST = ROOT / "reports/kda_system/serving_layer_ablation_20261126/layer1_prefill_breakdown_20261126/profile_diag_v1"
DEST.mkdir(parents=True, exist_ok=False)
sys.path.insert(0, str(ROOT / "research/kda_system"))
from balanced_affinity import configure

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n")
    temp.replace(path)

plan = json.loads((SOURCE / "plan.json").read_text())
assert plan["expected_cohorts"] == 54
assert plan["labels"] == ["fixed_A", "fixed_B", "fixed_optimized"]
for rel, digest in plan["hashes"].items():
    assert sha(ROOT / rel) == digest, rel
sglang_dir = Path(importlib.util.find_spec("sglang").origin).parent
for rel, digest in plan["sglang_source_sha256"].items():
    assert sha(sglang_dir / rel) == digest, rel
shutil.copy2(SOURCE / "plan.json", DEST / "plan.json")
shutil.copy2(SOURCE / "payload.json", DEST / "payload.json")
shutil.copytree(SOURCE / "plugin", DEST / "plugin")
layer_runtime = ROOT / "research/kda_system/serving_layer_ablation_20261126/layer1_profile_runtime.py"
shutil.copy2(layer_runtime, DEST / "plugin" / "full_revalidation_runtime.py")
source_plugin = SOURCE / "plugin"
assert all(
    sha(p) == sha(DEST / "plugin" / p.name)
    for p in source_plugin.glob("*.py")
    if p.name != "full_revalidation_runtime.py"
)
write(DEST / "manifest.json", {
    "source_campaign": str(SOURCE.relative_to(ROOT)),
    "source_plan_sha256": sha(SOURCE / "plan.json"),
    "profile_script_sha256": sha(__file__),
    "plugin_sha256": {p.name: sha(p) for p in (DEST / "plugin").glob("*.py")},
    "selection": [case["case_id"] for case in plan["cases"]],
    "selection_rule": "Reuse all six frozen prompt geometries and the original 128-token output budget; one separate model load, A / final / B per case.",
    "selected_layer_runtime_sha256": sha(layer_runtime),
    "interpretation": "Only selected layer1 prefill submodule clocks are instrumented; decode submodule clocks are disabled. This is a separate explanatory diagnosis, not a performance headline.",
})
payload = json.loads((DEST / "payload.json").read_text())
cases = {row["case_id"]: row for row in plan["cases"]}
for case in (row["case_id"] for row in plan["cases"]):
    assert case in cases
status_path = DEST / "status.json"
status = {
    "complete": False,
    "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "pid": os.getpid(),
    "rows": [],
    "warmups": [],
    "server": None,
    "active": "starting",
}
def save():
    write(status_path, status)
save()
control_path = DEST / "control.json"
server = None
BASE_URL = "http://127.0.0.1:30000"

def get(endpoint):
    with urllib.request.urlopen(BASE_URL + endpoint, timeout=5) as response:
        return json.load(response)

def configure_measurement(label, measurement, profile):
    write(control_path, {
        "label": label,
        "measurement": measurement,
        "geometry": True,
        "profile": profile,
    })

def generate(case, label, measurement, profile):
    configure_measurement(label, measurement, profile)
    names = case["requests"]
    requests = [payload[name] for name in names]
    assert len({q["output_tokens"] for q in requests}) == 1
    body = {
        "rid": [measurement + "_" + name for name in names],
        "input_ids": [q["input_ids"] for q in requests],
        "sampling_params": {
            "max_new_tokens": requests[0]["output_tokens"],
            "temperature": 0,
            "ignore_eos": True,
        },
        "stream": True,
    }
    request = urllib.request.Request(
        BASE_URL + "/generate",
        data=json.dumps(body, separators=(",", ":")).encode(),
        headers={"Content-Type": "application/json"},
    )
    first = [None] * len(names)
    completed = [None] * len(names)
    final = [None] * len(names)
    origin = time.perf_counter_ns()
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
            now = time.perf_counter_ns() - origin
            index = item["index"]
            assert 0 <= index < len(names)
            meta = item.get("meta_info", {})
            assert meta["id"] == body["rid"][index]
            if meta.get("completion_tokens", 0) and first[index] is None:
                first[index] = now
            final[index] = item
            if meta.get("finish_reason") is not None:
                assert completed[index] is None
                completed[index] = now
    result = []
    for i, (name, item) in enumerate(zip(names, requests)):
        assert first[i] is not None and completed[i] is not None and final[i] is not None
        meta = final[i]["meta_info"]
        assert meta["prompt_tokens"] == item["input_tokens"]
        assert meta["completion_tokens"] == item["output_tokens"]
        assert meta.get("cached_tokens", 0) == 0
        output = final[i]["output_ids"]
        assert len(output) == item["output_tokens"]
        result.append({
            "request": name,
            "input_tokens": item["input_tokens"],
            "output_tokens": item["output_tokens"],
            "ttft_ms": first[i] / 1e6,
            "e2e_ms": completed[i] / 1e6,
            "output_sha256": hashlib.sha256(json.dumps(output).encode()).hexdigest(),
        })
    row = {
        "case": case["case_id"],
        "label": label,
        "measurement": measurement,
        "profile_enabled": profile,
        "elapsed_ms": max(x["e2e_ms"] for x in result),
        "requests": result,
    }
    return row

def stop_server():
    global server
    if server is None:
        return
    if server.poll() is None:
        try:
            os.killpg(server.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            server.wait(timeout=45)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()
    server = None

def interrupted(sig, frame):
    raise KeyboardInterrupt("Diagnostic interrupted")

signal.signal(signal.SIGTERM, interrupted)
signal.signal(signal.SIGINT, interrupted)
try:
    with (ROOT / "reports/servegen_evaluation/.pipeline.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            get("/get_model_info")
        except Exception:
            pass
        else:
            raise RuntimeError("Port 30000 is occupied by a serving process")
        cpus = configure(64)
        import torch
        torch.set_num_threads(64)
        torch.set_num_interop_threads(1)
        os.sched_setaffinity(0, cpus)
        env = {
            **os.environ,
            "LD_PRELOAD": "",
            "PYTHONPATH": str(DEST / "plugin"),
            "AMX_KIMI_CPU_PLUGIN": "1",
            "AMX_KIMI_KDA_VARIANT": "baseline",
            "SGLANG_CPU_OMP_THREADS_BIND": ",".join(map(str, cpus)),
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "AMX_KIMI_AFFINITY_PATH": str(DEST / "affinity.json"),
            "AMX_DIAG_CONTROL": str(control_path),
            "AMX_DIAG_PROFILE": str(DEST / "profile.jsonl"),
            "AMX_REVALIDATION_GEOMETRY": str(DEST / "geometry.jsonl"),
            "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "false",
            "SGLANG_DIAG_BYPASS_HEALTH_GENERATE": "1",
        }
        for key in (
            "OMP_PLACES", "OMP_PROC_BIND", "OMP_WAIT_POLICY",
            "AMX_KIMI_CAPTURE_PATH", "AMX_KIMI_PROFILE_PATH",
            "MALLOC_MMAP_THRESHOLD_", "MALLOC_TRIM_THRESHOLD_",
        ):
            env.pop(key, None)
        configure_measurement("fixed_A", "loading", False)
        command = [sys.executable] + plan["original_command"][1:]
        status["active"] = "loading_model"
        status["server"] = {
            "command": command,
            "env": {
                key: env[key]
                for key in (
                    "LD_PRELOAD", "PYTHONPATH", "AMX_KIMI_CPU_PLUGIN",
                    "AMX_KIMI_KDA_VARIANT", "SGLANG_CPU_OMP_THREADS_BIND",
                    "AMX_DIAG_CONTROL", "AMX_DIAG_PROFILE",
                    "AMX_REVALIDATION_GEOMETRY",
                )
            },
        }
        save()
        with (DEST / "server.log").open("w") as log:
            server = subprocess.Popen(
                command, cwd=ROOT, env=env, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
            status["server"]["pid"] = server.pid
            save()
            deadline = time.monotonic() + 900
            while True:
                if server.poll() is not None:
                    raise RuntimeError("Server exited before readiness: " + str(server.returncode))
                try:
                    model_info = get("/get_model_info")
                    server_info = get("/server_info")
                    assert model_info["model_type"] == "kimi_linear"
                    assert not model_info["has_image_understanding"]
                    assert server_info["device"] == "cpu"
                    assert server_info["max_running_requests"] == 8
                    assert server_info["disable_radix_cache"]
                    status["server"]["model_info"] = {
                        "model_type": model_info["model_type"],
                        "device": server_info["device"],
                        "max_running_requests": server_info["max_running_requests"],
                        "disable_radix_cache": server_info["disable_radix_cache"],
                        "version": server_info.get("version"),
                    }
                    break
                except Exception:
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Readiness timeout")
                    time.sleep(5)
            status["active"] = "warmup"
            save()
            warmup_case = {
                "case_id": "warmup1024",
                "requests": [plan["warmup_request"]],
            }
            for label in ("fixed_A", "fixed_optimized"):
                row = generate(warmup_case, label, "warmup_" + label, False)
                status["warmups"].append(row)
                save()
            affinity = json.loads((DEST / "affinity.json").read_text())
            assert affinity["complete"]
            assert sorted(affinity["worker_cpus"]) == sorted(cpus)
            assert all(count == 1 for count in affinity["worker_affinity_counts"])
            status["server"]["affinity"] = {
                "complete": True,
                "worker_count": len(affinity["worker_cpus"]),
                "one_cpu_per_worker": True,
            }
            save()
            for case_id in (row["case_id"] for row in plan["cases"]):
                for label in ("fixed_A", "fixed_optimized", "fixed_B"):
                    measurement = "diag_" + case_id + "_" + label
                    status["active"] = measurement
                    save()
                    row = generate(cases[case_id], label, measurement, True)
                    status["rows"].append(row)
                    save()
                    print(
                        "PROFILE", case_id, label,
                        "elapsed_ms", round(row["elapsed_ms"], 3),
                        flush=True,
                    )
            grouped = {}
            for row in status["rows"]:
                grouped.setdefault(row["case"], {})[row["label"]] = row
            for case_id, arms in grouped.items():
                assert set(arms) == {"fixed_A", "fixed_B", "fixed_optimized"}
                assert [r["output_sha256"] for r in arms["fixed_A"]["requests"]] == [
                    r["output_sha256"] for r in arms["fixed_B"]["requests"]
                ], case_id
            lines = [json.loads(line) for line in (DEST / "profile.jsonl").read_text().splitlines()]
            for row in status["rows"]:
                assert any(line["measurement"] == row["measurement"] for line in lines)
            status["profile_forward_records"] = len(lines)
        stop_server()
        status["complete"] = True
        status["active"] = None
        status["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        save()
except BaseException as error:
    status["error"] = repr(error)
    status["active"] = None
    save()
    raise
finally:
    stop_server()
print("DIAGNOSTIC PROFILE COMPLETE", len(status["rows"]), flush=True)
