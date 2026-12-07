"""Launch a truncated native SGLang K3 layer on CPU in Docker."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
SYS = ROOT / "research/kda_system"
sys.path.insert(0, str(SYS))
from balanced_affinity import configure, verify

cpus = configure(64)
os.environ["AMX_K3_LOAD_REAL_LAYER"] = "1"
os.environ["AMX_K3_STAGE_PROFILE"] = "1"
REAL_LAYER = True
TOKENS = int(os.environ.get("AMX_K3_TOKENS", "1024"))
WARMUPS = int(os.environ.get("AMX_K3_WARMUPS", "2"))
REPS = int(os.environ.get("AMX_K3_REPS", "6"))
assert 1 <= TOKENS <= 2048 and 0 <= WARMUPS <= 20 and 1 <= REPS <= 50
MODEL = SYS / "small_models_20261129/k3_layer0_model"
PLUGIN = SYS / "small_models_20261129/k3_plugin"
DEST = ROOT / "reports/kda_system/small_models_20261129" / (
    ("k3_small_layer0_" if REAL_LAYER else "dummy_smoke_")
    + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
)
DEST.mkdir(parents=True, exist_ok=False)
TRACE = DEST / "layer_trace.jsonl"
LOG = DEST / "server.log"
STATUS = DEST / "status.json"
BASE = "http://127.0.0.1:30001"
server = None


def save(row):
    STATUS.write_text(json.dumps(row, indent=2) + "\n")


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=5) as result:
        return json.load(result)


record = {"complete": False, "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
          "model": str(MODEL), "affinity": verify(64, cpus),
          "trained_layer_weights": REAL_LAYER, "input_tokens": TOKENS,
          "warmups_requested": WARMUPS, "repetitions_requested": REPS,
          "warmup_rows": [], "measurement_rows": [],
          "stage_profile": os.environ.get("AMX_K3_STAGE_PROFILE") == "1",
          "profile_custom_ops": os.environ.get("AMX_K3_PROFILE_OPS") == "1"}
source_receipt = json.loads((ROOT / "models/Kimi-K3-4.6B-A4.5B-small/source.json").read_text())
assert source_receipt["complete"] and source_receipt["repo"] == "inference-optimization/Kimi-K3-4.6B-A4.5B-small"
record["source_revision"] = source_receipt["revision"]
record["source_weight_sha256"] = source_receipt["files"]["model.safetensors"]["sha256"]
save(record)
TRACE.write_text("")
try:
    with (ROOT / "reports/servegen_evaluation/.pipeline.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            get("/get_model_info")
        except Exception:
            pass
        else:
            raise RuntimeError("Port 30001 already occupied")
        env = {**os.environ,
               "LD_PRELOAD": "",
               "PYTHONPATH": str(PLUGIN),
               "AMX_K3_SGLANG_LAYER_PROBE": "1",
               "AMX_K3_LAYER_TRACE": str(TRACE),
               "SGLANG_CPU_OMP_THREADS_BIND": ",".join(map(str, cpus)),
               "OPENBLAS_NUM_THREADS": "1",
               "NUMEXPR_NUM_THREADS": "1"}
        for key in ("OMP_PLACES", "OMP_PROC_BIND", "OMP_WAIT_POLICY"):
            env.pop(key, None)
        command = [sys.executable, "-m", "sglang.launch_server",
                   "--model-path", str(MODEL),
                   "--served-model-name", "k3-small-layer0-truncated",
                   "--device", "cpu", "--attention-backend", "intel_amx",
                   "--dtype", "bfloat16", "--tp", "1",
                   "--load-format", "dummy", "--random-seed", "20261108",
                   "--cuda-graph-backend-decode", "disabled",
                   "--cuda-graph-backend-prefill", "disabled",
                   "--disable-overlap-schedule", "--disable-radix-cache",
                   "--mamba-radix-cache-strategy", "no_buffer",
                   "--context-length", "2048", "--chunked-prefill-size", "2048",
                   "--max-prefill-tokens", "2048", "--max-total-tokens", "4096",
                   "--max-running-requests", "2", "--mem-fraction-static", "0.8",
                   "--watchdog-timeout", "1800", "--trust-remote-code",
                   "--host", "127.0.0.1", "--port", "30001"]
        record["command"] = command
        save(record)
        os.sched_setaffinity(0, cpus)
        with LOG.open("w") as stream:
            server = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream,
                                      stderr=subprocess.STDOUT, start_new_session=True)
        record["server_pid"] = server.pid
        save(record)
        deadline = time.monotonic() + 600
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"Server exited during startup: {server.returncode}")
            try:
                info = get("/get_model_info")
                assert info["model_type"] == "kimi_linear"
                record["model_info"] = info
                break
            except Exception:
                if time.monotonic() > deadline:
                    raise RuntimeError("Server readiness timeout")
                time.sleep(3)
        time.sleep(10)
        for phase, count in (("warmup", WARMUPS), ("measurement", REPS)):
            for rep in range(count):
                previous_count = len(TRACE.read_text().splitlines())
                body = {
                    "rid": f"k3_layer_{phase}_{rep}",
                    "input_ids": [i % 32000 + 1 for i in range(TOKENS)],
                    "sampling_params": {
                        "max_new_tokens": 1, "temperature": 0, "ignore_eos": True
                    },
                    "stream": True,
                }
                request = urllib.request.Request(
                    BASE + "/generate", data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"})
                final = None
                tick = time.perf_counter_ns()
                with urllib.request.urlopen(request, timeout=900) as response:
                    for raw in response:
                        if not raw.startswith(b"data:"):
                            continue
                        payload = raw[5:].strip()
                        if payload == b"[DONE]":
                            break
                        final = json.loads(payload)
                        if "error" in final:
                            raise RuntimeError(str(final["error"]))
                elapsed_ms = (time.perf_counter_ns() - tick) / 1e6
                assert final is not None and len(final.get("output_ids", [])) == 1
                new_traces = [
                    json.loads(line) for line in TRACE.read_text().splitlines()[previous_count:]
                    if line.strip()
                ]
                matched = [
                    item for item in new_traces
                    if item["attention"]["mode"] == "EXTEND"
                    and item["attention"]["mixed_shape"][0] == TOKENS
                ]
                assert len(matched) == 1, [
                    (item["attention"]["mode"], item["attention"]["mixed_shape"])
                    for item in new_traces
                ]
                row = matched[0]
                assert row["layer_class"] == "KimiK3DecoderLayer"
                assert row["mlp_class"] == "KimiK3MLP"
                assert row["activation"] == "SituAndMul"
                assert row["mlp_gate_up_amx"] and row["mlp_down_amx"]
                assert row["attention"]["qkvg_amx"] and row["attention"]["output_proj_amx"]
                if record["stage_profile"]:
                    assert row.get("stage_ms") and row["stage_ms"]["mlp"] > 0
                if record["profile_custom_ops"]:
                    events = row["custom_op_events"]
                    assert events.get("sgl_kernel::weight_packed_linear", 0) >= 4, events
                    assert events.get("kda_gpu_graph_baseline::forward") == 1, events
                sample = {
                    "phase": phase, "rep": rep, "elapsed_ms": elapsed_ms,
                    "output_ids": final["output_ids"], "layer_trace": row,
                }
                record["warmup_rows" if phase == "warmup" else "measurement_rows"].append(sample)
                save(record)
                if phase == "measurement":
                    print("K3_SGLANG_LAYER_SAMPLE", rep, round(row["layer_ms"], 3), flush=True)
        measured = record["measurement_rows"]
        assert len(measured) == REPS
        assert all(sample["output_ids"] == measured[0]["output_ids"] for sample in measured)
        traces = [json.loads(line) for line in TRACE.read_text().splitlines() if line.strip()]
        row = measured[-1]["layer_trace"]
        record.update(
            complete=True,
            finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            trace_count=len(traces), selected_trace=row,
            output_ids=measured[-1]["output_ids"],
            outputs_stable_across_repetitions=True,
        )
        save(record)
        print("K3_SGLANG_LAYER_PROBE_COMPLETE", json.dumps({
            "repetitions": REPS, "layer_ms": row["layer_ms"],
            "operator_ms": row["attention"]["operator_ms"],
            "mlp_gate_up_amx": row["mlp_gate_up_amx"],
            "mlp_down_amx": row["mlp_down_amx"]}), flush=True)
except BaseException as error:
    record["error"] = repr(error)
    save(record)
    raise
finally:
    if server is not None and server.poll() is None:
        os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(timeout=45)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()
