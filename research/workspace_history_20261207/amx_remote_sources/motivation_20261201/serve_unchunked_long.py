"""A3B serving A/B/A with SGLang chunked prefill disabled (8K/16K/32K)."""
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
SOURCE = ROOT / "research/kda_system/gpu_graph_ab_v2_20261201"
PLUGIN = SOURCE / "profile_plugin"
CAMPAIGN = ROOT / "reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4"
PLAN = json.loads((CAMPAIGN / "plan.json").read_text())
PAYLOAD = json.loads((CAMPAIGN / "payload.json").read_text())
LENGTHS = (8192, 16384, 32768)
MAX_TOKENS = max(LENGTHS)
REPS = 3
OUT = ROOT / "reports/kda_system/motivation_20261201"
DEST = OUT / ("a3b_unchunked_long_" +
              datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
DEST.mkdir(parents=True, exist_ok=False)
BASE_URL = "http://127.0.0.1:30000"
CONTROL = DEST / "control.json"
TRACE = DEST / "layer_trace.jsonl"
STATUS = DEST / "status.json"
LOG = DEST / "server.log"
server = None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n")
    temp.replace(path)


def get(path):
    with urllib.request.urlopen(BASE_URL + path, timeout=5) as response:
        return json.load(response)


def input_ids_for_length(recorded, length):
    assert len(recorded) == 6843
    continuation = recorded[1:]
    return (recorded + continuation * ((length - len(recorded)) // len(continuation) + 2))[:length]


def generate(length, phase, rep, arm, variant):
    case = next(row for row in PLAN["cases"] if row["case_id"] == "L_B1")
    assert len(case["requests"]) == 1
    name = case["requests"][0]
    ids = input_ids_for_length(PAYLOAD[name]["input_ids"], length)
    write_json(CONTROL, dict(length=length, phase=phase, rep=rep,
                             arm=arm, variant=variant))
    rid = f"unchunked_{length}_{phase}_r{rep}_a{arm}_{variant}"
    body = {
        "rid": [rid],
        "input_ids": [ids],
        "sampling_params": {"max_new_tokens": 1, "temperature": 0,
                            "ignore_eos": True},
        "stream": True,
    }
    request = urllib.request.Request(
        BASE_URL + "/generate",
        data=json.dumps(body, separators=(",", ":")).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter_ns()
    first_token_ns = None
    final = None
    with urllib.request.urlopen(request, timeout=1200) as response:
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            event = raw[5:].strip()
            if event == b"[DONE]":
                break
            item = json.loads(event)
            if "error" in item:
                raise RuntimeError(str(item["error"]))
            assert item["index"] == 0
            final = item
            if first_token_ns is None and item.get("output_ids"):
                first_token_ns = time.perf_counter_ns()
    assert final is not None and first_token_ns is not None
    info = final["meta_info"]
    assert info["id"] == rid
    assert info["prompt_tokens"] == length
    assert info["completion_tokens"] == 1
    assert info.get("cached_tokens", 0) == 0
    assert len(final["output_ids"]) == 1
    return {
        "length": length, "phase": phase, "rep": rep, "arm": arm,
        "variant": variant, "output_ids": final["output_ids"],
        "ttft_ms": (first_token_ns - start) / 1e6,
        "elapsed_ms": (time.perf_counter_ns() - start) / 1e6,
    }


def replace_option(command, flag, value):
    assert command.count(flag) == 1, (flag, command)
    command[command.index(flag) + 1] = str(value)


status = {
    "complete": False,
    "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "scope": "real A3B SGLang serving; one request, one output token",
    "lengths": LENGTHS,
    "repetitions": REPS,
    "chunked_prefill_size": -1,
    "max_prefill_tokens": MAX_TOKENS,
    "source_sha256": {
        str(path.relative_to(ROOT)): sha(path) for path in (
            Path(__file__),
            SOURCE / "kda_graph_ab_v2.cpp",
            SOURCE / "runtime_ab.py",
            PLUGIN / "profile_runtime.py",
            PLUGIN / "sitecustomize.py",
            ROOT / "research/kda_system/moe_workspace_20261129/runtime.py",
            ROOT / "research/kda_system/allocator_reuse_20261129/plan.json",
        )
    },
    "binary_receipt": json.loads(
        (ROOT / ".cache/torch_extensions/kda_graph_ab_v2_20261201/receipt.json").read_text()
    ),
    "moe_binary_sha256": sha(
        ROOT / ".cache/moe_workspace_20261129/build/sgl_moe_workspace_20261129.so"),
    "pool_binary_sha256": sha(
        ROOT / ".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so"),
    "warmups": [], "rows": [],
}
write_json(STATUS, status)
write_json(CONTROL, dict(length=0, phase="startup", rep=-1, arm=-1,
                         variant="baseline"))
TRACE.write_text("")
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
        env = {
            **os.environ,
            "LD_PRELOAD": "",
            "PYTHONPATH": str(PLUGIN),
            "AMX_KDA_LAYER_PROFILE": "1",
            "AMX_KDA_AB_CONTROL": str(CONTROL),
            "AMX_MOE_DEFAULT_VARIANT": "candidate",
            "AMX_MOE_WORKSPACE_MAX_TOKENS": str(MAX_TOKENS),
            "AMX_LAYER_PROFILE_MAX_TOKENS": str(MAX_TOKENS),
            "AMX_POOL_MAX_BYTES": str(8 << 30),
            "AMX_LAYER_PROFILE_CONTROL": str(CONTROL),
            "AMX_LAYER_PROFILE_OUTPUT": str(TRACE),
            "AMX_LAYER_PROFILE_ID": "1",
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
        command = [sys.executable] + PLAN["original_command"][1:]
        replace_option(command, "--chunked-prefill-size", -1)
        replace_option(command, "--max-prefill-tokens", MAX_TOKENS)
        status["command"] = command
        status["affinity_cpus"] = cpus
        write_json(STATUS, status)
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
                server_info = get("/server_info")
                assert info["model_type"] == "kimi_linear"
                assert server_info["device"] == "cpu"
                assert server_info["disable_radix_cache"]
                assert server_info["chunked_prefill_size"] == -1
                assert server_info["max_prefill_tokens"] >= MAX_TOKENS
                break
            except Exception:
                if time.monotonic() > deadline:
                    raise RuntimeError("Server readiness timeout")
                time.sleep(5)
        status["ready_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        write_json(STATUS, status)
        time.sleep(10)
        for length in LENGTHS:
            for arm, variant in enumerate(("baseline", "amx")):
                status["active"] = dict(length=length, phase="warmup",
                                        arm=arm, variant=variant)
                write_json(STATUS, status)
                row = generate(length, "warmup", 0, arm, variant)
                status["warmups"].append(row)
                write_json(STATUS, status)
                print("UNCHUNKED_WARMUP", length, variant,
                      round(row["elapsed_ms"], 1), flush=True)
            for rep in range(REPS):
                for arm, variant in enumerate(("baseline", "amx", "baseline")):
                    status["active"] = dict(length=length, phase="measurement",
                                            rep=rep, arm=arm, variant=variant)
                    write_json(STATUS, status)
                    row = generate(length, "measurement", rep, arm, variant)
                    status["rows"].append(row)
                    write_json(STATUS, status)
                    print("UNCHUNKED_MEASURE", length, rep, arm, variant,
                          round(row["elapsed_ms"], 1), flush=True)
        traces = [json.loads(line) for line in TRACE.read_text().splitlines()
                  if line.strip()]
        measured = [row for row in traces
                    if row["control"]["phase"] == "measurement"]
        assert len(measured) == len(LENGTHS) * 3 * REPS
        counts = {}
        for length in LENGTHS:
            for rep in range(REPS):
                for arm, variant in enumerate(("baseline", "amx", "baseline")):
                    cohort = [
                        row for row in measured
                        if row["control"]["length"] == length
                        and row["control"]["rep"] == rep
                        and row["control"]["arm"] == arm
                    ]
                    assert len(cohort) == 1, (length, rep, arm, cohort)
                    row = cohort[0]
                    assert row["variant"] == variant
                    assert row["tokens"] == length
                    assert row["batch_size"] == 1
                    assert row["extend_prefix_lens_cpu"] == [0]
                    assert row["operator_calls"] == 1
                    assert row["moe_cpu_calls"] == 1
                    assert row["selected_moe_candidate_calls"] == 1
                    assert row["pool_before"] is not None and row["pool_after"] is not None
                    assert row["layer_ns"]["total"] > 0
                    assert row["operator_phase_ms"]["recurrence"] > 0
                    counts[f"{length}_r{rep}_a{arm}"] = 1
        status["trace"] = {
            "records": len(traces), "measured_records": len(measured),
            "forward_counts": counts,
            "measured_pool_miss_deltas": [
                row["pool_after"]["misses"] - row["pool_before"]["misses"]
                for row in measured
            ],
        }
        status["outputs_equal_by_length"] = {
            str(length): len({
                tuple(row["output_ids"]) for row in status["rows"]
                if row["length"] == length
            }) == 1 for length in LENGTHS
        }
        status["complete"] = True
        status["active"] = None
        status["finished_utc"] = datetime.datetime.now(
            datetime.timezone.utc).isoformat()
        write_json(STATUS, status)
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
print("UNCHUNKED_LONG_COMPLETE", len(status["rows"]), flush=True)
