"""One-server correctness smoke test for the unified KDA operator.

This is a system validation. Its instrumented clocks are not benchmark data.
"""
from pathlib import Path
import argparse
import datetime
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
SOURCE = ROOT / "research/kda_system/short_conv_support_20261127/unified_operator_20261128"
CAMPAIGN = ROOT / "reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4"
PLAN = json.loads((CAMPAIGN / "plan.json").read_text())
PAYLOAD = json.loads((CAMPAIGN / "payload.json").read_text())
BASE = "http://127.0.0.1:30000"
CASES = ("S_B1", "M_B4_equal")
parser = argparse.ArgumentParser()
parser.add_argument("--shadow", action="store_true")
args = parser.parse_args()
name = "shadow_optimized_v2" if args.shadow else "normal_optimized_v2"
DEST = ROOT / "reports/kda_system/short_conv_support_20261127/unified_operator_20261128" / name
DEST.mkdir(parents=True, exist_ok=True)
TRACE = DEST / "operator_trace.jsonl"
TRACE.write_text("")
LOG = DEST / "server.log"
STATUS = DEST / "status.json"
server = None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(data):
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(STATUS)


def endpoint(path):
    with urllib.request.urlopen(BASE + path, timeout=5) as stream:
        return json.load(stream)


def generate(case_id):
    case = next(row for row in PLAN["cases"] if row["case_id"] == case_id)
    names = case["requests"]
    body = {
        "rid": [name + "_" + ("shadow" if args.shadow else "normal") for name in names],
        "input_ids": [PAYLOAD[name]["input_ids"] for name in names],
        "sampling_params": {"max_new_tokens": 4, "temperature": 0, "ignore_eos": True},
        "stream": True,
    }
    request = urllib.request.Request(
        BASE + "/generate",
        data=json.dumps(body, separators=(",", ":")).encode(),
        headers={"Content-Type": "application/json"},
    )
    final = [None] * len(names)
    start = time.perf_counter_ns()
    with urllib.request.urlopen(request, timeout=900) as response:
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            event = raw[5:].strip()
            if event == b"[DONE]":
                break
            row = json.loads(event)
            if "error" in row:
                raise RuntimeError(str(row["error"]))
            i = row["index"]
            final[i] = row
    output = []
    for i, name in enumerate(names):
        row = final[i]
        assert row is not None, name
        info = row["meta_info"]
        assert info["id"] == body["rid"][i]
        assert info["prompt_tokens"] == PAYLOAD[name]["input_tokens"]
        assert info["completion_tokens"] == 4
        assert info.get("cached_tokens", 0) == 0
        ids = row["output_ids"]
        assert len(ids) == 4
        output.append({
            "request": name, "output_ids": ids,
            "output_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        })
    return {
        "case": case_id, "requests": output,
        "smoke_elapsed_ms": (time.perf_counter_ns() - start) / 1e6,
    }


status = {
    "complete": False, "mode": name,
    "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "results": [], "checks": [],
    "source_sha256": {x: sha(SOURCE / x) for x in
                      ("kda_unified_v2.cpp", "build_v2.py", "validate_v2.py", "unified_runtime.py", "sitecustomize.py", "smoke_serving.py", "fp32_conv.py", "kda_runtime.py", "direct_short_conv_runtime.py", "resident_bridge_v3.py")},
    "binary_receipt": json.loads((ROOT / ".cache/torch_extensions/kda_unified_cpu_v2_20261128/receipt.json").read_text()),
    "model_revision": PLAN["model_revision"],
    "image_digest": "sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503",
}
save(status)
try:
    with (ROOT / "reports/servegen_evaluation/.pipeline.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            endpoint("/get_model_info")
        except Exception:
            pass
        else:
            raise RuntimeError("Port 30000 is occupied")
        sys.path.insert(0, str(ROOT / "research/kda_system"))
        from balanced_affinity import configure, verify
        cpus = configure(64)
        import torch
        torch.set_num_threads(64)
        torch.set_num_interop_threads(1)
        status["launch_affinity"] = verify(64, cpus)
        os.sched_setaffinity(0, cpus)
        env = {
            **os.environ,
            "LD_PRELOAD": "",
            "PYTHONPATH": str(SOURCE),
            "AMX_KDA_UNIFIED_PLUGIN": "1",
            "AMX_UNIFIED_SHADOW": "1" if args.shadow else "0",
            "AMX_UNIFIED_CORE": "optimized",
            "AMX_UNIFIED_PROFILE": "1",
            "AMX_UNIFIED_TRACE": str(TRACE),
            "SGLANG_CPU_OMP_THREADS_BIND": ",".join(map(str, cpus)),
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "false",
            "SGLANG_DIAG_BYPASS_HEALTH_GENERATE": "1",
        }
        for key in ("OMP_PLACES", "OMP_PROC_BIND", "OMP_WAIT_POLICY",
                    "AMX_KIMI_CPU_PLUGIN", "AMX_DIAG_CONTROL",
                    "MALLOC_MMAP_THRESHOLD_", "MALLOC_TRIM_THRESHOLD_"):
            env.pop(key, None)
        command = [sys.executable] + PLAN["original_command"][1:]
        status["command"] = command
        save(status)
        with LOG.open("w") as log:
            server = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                      stderr=subprocess.STDOUT, start_new_session=True)
        status["server_pid"] = server.pid
        save(status)
        deadline = time.monotonic() + 900
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"Server exited during startup: {server.returncode}")
            try:
                info = endpoint("/get_model_info")
                server_info = endpoint("/server_info")
                assert info["model_type"] == "kimi_linear"
                assert server_info["device"] == "cpu"
                assert server_info["disable_radix_cache"]
                break
            except Exception:
                if time.monotonic() > deadline:
                    raise RuntimeError("Server readiness timeout")
                time.sleep(5)
        status["ready_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        save(status)
        for case in CASES:
            status["active_case"] = case
            save(status)
            row = generate(case)
            status["results"].append(row)
            save(status)
            print("UNIFIED_SMOKE_CASE", name, case, row["smoke_elapsed_ms"], flush=True)
        lines = [json.loads(x) for x in TRACE.read_text().splitlines() if x.strip()]
        assert lines
        for line in lines:
            assert line["operator_calls"] > 0, line
            assert line["core"] == "optimized", line
            assert line["operator_calls"] == len(line["layer_ids"]), line
            assert len(line["layer_ids"]) == len(set(line["layer_ids"])), line
            if args.shadow:
                assert line["shadow_checks"] == line["operator_calls"], line
            else:
                assert line["shadow_checks"] == 0, line
        assert any("DECODE" in line["mode"].upper() for line in lines)
        assert any("EXTEND" in line["mode"].upper() for line in lines)
        shapes = {tuple(line["layer_ids"]) for line in lines}
        assert len(shapes) == 1, shapes
        status["checks"] = {
            "forwards": len(lines),
            "operator_calls": sum(line["operator_calls"] for line in lines),
            "kda_layers_per_forward": len(next(iter(shapes))),
            "layer_ids": list(next(iter(shapes))),
            "bitwise_shadow_checks": sum(line["shadow_checks"] for line in lines),
            "prefill_forwards": sum("EXTEND" in x["mode"].upper() for x in lines),
            "decode_forwards": sum("DECODE" in x["mode"].upper() for x in lines),
            "one_operator_call_per_layer": True,
        }
        status["complete"] = True
        status["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        status.pop("active_case", None)
        save(status)
except BaseException as error:
    status["error"] = repr(error)
    save(status)
    raise
finally:
    if server is not None and server.poll() is None:
        os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(timeout=45)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()
print("UNIFIED_SERVING_SMOKE_COMPLETE", name, flush=True)
