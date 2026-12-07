"""Real-weight Ling-3.0-tiny-fp8 KDA+MoE layer-1 prefill breakdown."""
from pathlib import Path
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
HERE = ROOT / "research/kda_system/small_models_20261129"
SOURCE = ROOT / "models/Ling-3.0-tiny-fp8"
MODEL = HERE / "ling_layer1_model"
PLUGIN = HERE / "ling_plugin"
DEST = ROOT / "reports/kda_system/small_models_20261129" / (
    "ling_fp8_layer1_" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
)
DEST.mkdir(parents=True, exist_ok=False)
TRACE = DEST / "layer_trace.jsonl"
LOG = DEST / "server.log"
STATUS = DEST / "status.json"
BASE = "http://127.0.0.1:30002"
TOKENS = int(os.environ.get("AMX_LING_TOKENS", "1024"))
WARMUPS = int(os.environ.get("AMX_LING_WARMUPS", "2"))
REPS = int(os.environ.get("AMX_LING_REPS", "6"))
assert 1 <= TOKENS <= 2048 and 0 <= WARMUPS <= 10 and 1 <= REPS <= 30
SERVER = None


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(data):
    STATUS.write_text(json.dumps(data, indent=2) + "\n")


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=5) as reply:
        return json.load(reply)


def generate(phase, rep, ids):
    body = {
        "rid": f"ling_fp8_layer1_{phase}_{rep}",
        "input_ids": ids,
        "sampling_params": {
            "max_new_tokens": 1, "temperature": 0, "ignore_eos": True
        },
        "stream": True,
    }
    request = urllib.request.Request(
        BASE + "/generate", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    final = None
    started = time.perf_counter_ns()
    with urllib.request.urlopen(request, timeout=900) as response:
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            value = raw[5:].strip()
            if value == b"[DONE]":
                break
            event = json.loads(value)
            if "error" in event:
                raise RuntimeError(str(event["error"]))
            final = event
    assert final is not None and len(final.get("output_ids", [])) == 1
    info = final["meta_info"]
    assert info["prompt_tokens"] == len(ids)
    assert info.get("cached_tokens", 0) == 0
    return {"phase": phase, "rep": rep, "output_ids": final["output_ids"],
            "elapsed_ms": (time.perf_counter_ns() - started) / 1e6}


metadata = json.loads((ROOT / "reports/kda_system/small_models_20261129/ling_tiny_fp8_metadata.json").read_text())
assert metadata["id"] == "inclusionAI/Ling-3.0-tiny-fp8"
source_receipt = SOURCE / "source.json"
assert source_receipt.exists(), "Verify model weights and write receipt before profiling"
from tokenizers import Tokenizer
tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
passage = (
    "A practical search service indexes documents, retrieves candidates, "
    "and ranks them for each query. It must balance quality, latency, and "
    "memory use while keeping responses grounded in the indexed text. "
)
ids = tokenizer.encode(passage * 80, add_special_tokens=False).ids[:TOKENS]
assert len(ids) == TOKENS
sys.path.insert(0, str(ROOT / "research/kda_system"))
from balanced_affinity import configure, verify
cpus = configure(64)
record = {
    "complete": False,
    "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "repo": metadata["id"], "revision": metadata["sha"],
    "model_dir": str(MODEL), "model_config_sha256": sha(MODEL / "config.json"),
    "source_config_sha256": sha(SOURCE / "config.json"),
    "model_scope": "four-layer real-weight prefix; target layer 1 matches full model", 
    "image_digest": "sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503",
    "source_sha256": {
        str(p.relative_to(ROOT)): sha(p)
        for p in (HERE / "ling_profile_runtime.py", HERE / "run_ling_layer.py",
                  PLUGIN / "sitecustomize.py")
    },
    "input_tokens": TOKENS, "input_kind": "natural text tokenized with pinned model tokenizer",
    "warmups_requested": WARMUPS, "repetitions_requested": REPS,
    "target_layer_id": 1, "affinity": verify(64, cpus),
    "warmup_rows": [], "measurement_rows": [],
}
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
            raise RuntimeError("Port 30002 is occupied")
        import torch
        torch.set_num_threads(64)
        torch.set_num_interop_threads(1)
        env = {
            **os.environ, "LD_PRELOAD": "", "PYTHONPATH": str(PLUGIN),
            "AMX_LING_KDA_PROBE": "1", "AMX_LING_LAYER_TRACE": str(TRACE),
            "AMX_LING_LAYER_ID": "1", "AMX_LING_TOKENS": str(TOKENS),
            "AMX_UNIFIED_SHADOW": "0", "AMX_KDA_UNIFIED_PLUGIN": "0",
            "AMX_LING_REBIND": os.environ.get("AMX_LING_REBIND", "1"),
            "SGLANG_CPU_OMP_THREADS_BIND": ",".join(map(str, cpus)),
            "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
        }
        for key in ("OMP_PLACES", "OMP_PROC_BIND", "OMP_WAIT_POLICY",
                    "AMX_UNIFIED_TRACE", "AMX_DIAG_CONTROL"):
            env.pop(key, None)
        command = [
            sys.executable, "-m", "sglang.launch_server",
            "--model-path", str(MODEL), "--served-model-name", "ling-tiny-fp8",
            "--device", "cpu", "--attention-backend", "intel_amx",
            "--dtype", "bfloat16", "--tp", "1", "--load-format", "auto",
            "--random-seed", "20261108", "--disable-overlap-schedule",
            "--cuda-graph-backend-decode", "disabled",
            "--cuda-graph-backend-prefill", "disabled",
            "--disable-radix-cache", "--mamba-radix-cache-strategy", "no_buffer",
            "--context-length", "4096", "--chunked-prefill-size", "2048",
            "--max-prefill-tokens", "2048", "--max-total-tokens", "8192",
            "--max-running-requests", "2", "--mem-fraction-static", "0.8",
            "--watchdog-timeout", "1800", "--trust-remote-code",
            "--host", "127.0.0.1", "--port", "30002",
        ]
        record["command"] = command
        record["thread_rebind"] = env["AMX_LING_REBIND"]
        save(record)
        os.sched_setaffinity(0, cpus)
        with LOG.open("w") as stream:
            SERVER = subprocess.Popen(
                command, cwd=ROOT, env=env, stdout=stream,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
        record["server_pid"] = SERVER.pid
        save(record)
        deadline = time.monotonic() + 900
        while True:
            if SERVER.poll() is not None:
                raise RuntimeError(f"Server exited during startup: {SERVER.returncode}")
            try:
                info = get("/get_model_info")
                assert info["model_type"] == "bailing_hybrid"
                record["model_info"] = info
                break
            except Exception:
                if time.monotonic() > deadline:
                    raise RuntimeError("Server readiness timeout")
                time.sleep(3)
        record["ready_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        save(record)
        time.sleep(10)
        for phase, count in (("warmup", WARMUPS), ("measurement", REPS)):
            for rep in range(count):
                previous = len(TRACE.read_text().splitlines())
                row = generate(phase, rep, ids)
                traces = [json.loads(x) for x in TRACE.read_text().splitlines()[previous:] if x.strip()]
                assert len(traces) == 1, traces
                trace = traces[0]
                assert trace["layer_id"] == 1 and trace["tokens"] == TOKENS
                assert trace["operator_calls"] == 1
                assert len(trace["operator_phases_ms"]) == 5
                assert trace["is_sparse"] and trace["mlp_class"] == "BailingMoE"
                assert trace["stage_ms"]["routed_experts"] > 0
                row["layer_trace"] = trace
                record["warmup_rows" if phase == "warmup" else "measurement_rows"].append(row)
                save(record)
                if phase == "measurement":
                    print("LING_FP8_LAYER_SAMPLE", rep,
                          round(trace["layer_ms"], 3), flush=True)
        measured = record["measurement_rows"]
        assert all(x["output_ids"] == measured[0]["output_ids"] for x in measured)
        record["complete"] = True
        record["output_ids"] = measured[0]["output_ids"]
        record["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        save(record)
except BaseException as error:
    record["error"] = repr(error)
    save(record)
    raise
finally:
    if SERVER is not None and SERVER.poll() is None:
        os.killpg(SERVER.pid, signal.SIGTERM)
        try:
            SERVER.wait(timeout=45)
        except subprocess.TimeoutExpired:
            os.killpg(SERVER.pid, signal.SIGKILL)
            SERVER.wait()
print("LING_FP8_LAYER_COMPLETE", DEST, flush=True)
