"""Real A3B serving correctness check: every routed MoE vs original, with poison."""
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
PLUGIN = HERE / "shadow_plugin"
CAMPAIGN = ROOT / "reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4"
PLAN = json.loads((CAMPAIGN / "plan.json").read_text())
PAYLOAD = json.loads((CAMPAIGN / "payload.json").read_text())
DEST = ROOT / "reports/kda_system/moe_workspace_20261129" / (
    "a3b_shadow_" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
)
DEST.mkdir(parents=True, exist_ok=False)
CONTROL = DEST / "control.json"
TRACE = DEST / "moe_shadow_trace.jsonl"
LOG = DEST / "server.log"
STATUS = DEST / "status.json"
BASE_URL = "http://127.0.0.1:30000"
CASES = (("M_B1", 1024), ("M_B1", 1286), ("L_B1", 4096))
SERVER = None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def get(path):
    with urllib.request.urlopen(BASE_URL + path, timeout=5) as response:
        return json.load(response)


def generate(case_id, token_limit, variant):
    case = next(x for x in PLAN["cases"] if x["case_id"] == case_id)
    name = case["requests"][0]
    ids = PAYLOAD[name]["input_ids"][:token_limit]
    assert len(ids) == token_limit
    phase = "validation" if variant == "candidate" else "baseline"
    write_json(CONTROL, dict(
        case_id=case_id, tokens=token_limit, variant=variant, phase=phase
    ))
    body = dict(
        rid=[f"moe_shadow_{case_id}_{token_limit}_{variant}"],
        input_ids=[ids],
        sampling_params=dict(max_new_tokens=1, temperature=0, ignore_eos=True),
        stream=True,
    )
    request = urllib.request.Request(
        BASE_URL + "/generate",
        data=json.dumps(body, separators=(",", ":")).encode(),
        headers={"Content-Type": "application/json"},
    )
    final = None
    start = time.perf_counter_ns()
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
            final = item
    assert final is not None
    info = final["meta_info"]
    assert info["id"] == body["rid"][0]
    assert info["prompt_tokens"] == token_limit
    assert info["completion_tokens"] == 1
    assert info.get("cached_tokens", 0) == 0
    output_ids = final["output_ids"]
    assert len(output_ids) == 1
    return dict(
        case_id=case_id, tokens=token_limit, variant=variant,
        output_ids=output_ids,
        elapsed_ms=(time.perf_counter_ns() - start) / 1e6,
    )


source_paths = [
    HERE / "runtime.py", HERE / "run_shadow.py",
    PLUGIN / "sitecustomize.py", PLUGIN / "shadow_runtime.py",
    ROOT / "research/kda_system/gpu_graph_cpu_baseline_20261128/unified_runtime_baseline.py",
]
status = dict(
    complete=False,
    started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    cases=[dict(case_id=x, tokens=n) for x, n in CASES],
    model_revision=PLAN["model_revision"],
    image_digest="sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503",
    source_sha256={str(p.relative_to(ROOT)): sha(p) for p in source_paths},
    workspace_binary_sha256=sha(ROOT / ".cache/moe_workspace_20261129/build/sgl_moe_workspace_20261129.so"),
    rows=[],
)
write_json(STATUS, status)
write_json(CONTROL, dict(case_id="startup", tokens=0, variant="baseline", phase="startup"))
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
        command = [sys.executable] + PLAN["original_command"][1:]
        status["command"] = command
        env = {
            **os.environ,
            "LD_PRELOAD": "",
            "PYTHONPATH": str(PLUGIN),
            "AMX_MOE_WORKSPACE_SHADOW": "1",
            "AMX_MOE_SHADOW_CONTROL": str(CONTROL),
            "AMX_MOE_SHADOW_TRACE": str(TRACE),
            "AMX_MOE_VARIANT_CONTROL": str(CONTROL),
            "AMX_MOE_WORKSPACE_MAX_TOKENS": "4096",
            "AMX_UNIFIED_SHADOW": "0",
            "AMX_UNIFIED_PROFILE": "0",
            "AMX_KDA_UNIFIED_PLUGIN": "0",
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
        for case_id, token_limit in CASES:
            status["active"] = dict(case_id=case_id, tokens=token_limit)
            write_json(STATUS, status)
            baseline = generate(case_id, token_limit, "baseline")
            candidate = generate(case_id, token_limit, "candidate")
            assert baseline["output_ids"] == candidate["output_ids"], (baseline, candidate)
            status["rows"].extend((baseline, candidate))
            write_json(STATUS, status)
            print("MOE_SHADOW_REQUEST", case_id, token_limit, candidate["output_ids"], flush=True)
        records = [json.loads(s) for s in TRACE.read_text().splitlines() if s.strip()]
        checked = [r for r in records if r["control"]["phase"] == "validation"]
        assert len(checked) == 26 * len(CASES), len(checked)
        counts = {}
        for case_id, token_limit in CASES:
            rows = [r for r in checked if r["control"]["case_id"] == case_id
                    and r["control"]["tokens"] == token_limit]
            assert len(rows) == 26, len(rows)
            layers = sorted(r["layer_id"] for r in rows)
            assert layers == list(range(1, 27)), layers
            assert all(
                len(r["checks"]) == 2
                and all(c["bitwise_equal"] and c["max_abs"] == 0.0 for c in r["checks"])
                and r["inputs_unchanged"] and r["reference_candidate_storage_distinct"]
                and r["reserve_count"] == 1
                and r["hidden_shape"][0] == token_limit
                for r in rows
            )
            assert len({(r["ids_ptr"], r["data_ptr"]) for r in rows}) == 1
            counts[f"{case_id}_{token_limit}"] = dict(
                layers=layers,
                min_unique_experts=min(r["unique_experts"] for r in rows),
                max_unique_experts=max(r["unique_experts"] for r in rows),
                hidden_shape=rows[0]["hidden_shape"],
                w1_shape=rows[0]["w1_shape"],
                w2_shape=rows[0]["w2_shape"],
                topk_shape=rows[0]["topk_shape"],
            )
        status["validated"] = dict(
            moe_calls=len(checked), comparisons=2 * len(checked),
            counts=counts, inputs_unchanged=True,
            output_ids_match=True, bitwise_outputs_match=True,
            workspace_pointer_stable=True,
        )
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
print("MOE_SHADOW_COMPLETE", DEST, flush=True)
