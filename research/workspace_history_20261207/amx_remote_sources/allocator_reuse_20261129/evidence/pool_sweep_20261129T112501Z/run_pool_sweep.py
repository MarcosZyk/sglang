"""A3B selected KDA layer prefill length sweep with the current BF16 MoE workspace."""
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
AUDIT = ROOT / "research/kda_system/a3b_length_sweep_20261129"
BASE = ROOT / "research/kda_system/gpu_graph_cpu_baseline_20261128"
WORKSPACE = ROOT / "research/kda_system/moe_workspace_20261129"
PLUGIN = HERE / "pool_plugin"
CAMPAIGN = ROOT / "reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4"
PLAN = json.loads((CAMPAIGN / "plan.json").read_text())
PAYLOAD = json.loads((CAMPAIGN / "payload.json").read_text())
CASE = next(x for x in PLAN["cases"] if x["case_id"] == "L_B1")
SOURCE_NAME = CASE["requests"][0]
SOURCE_IDS = PAYLOAD[SOURCE_NAME]["input_ids"]
LENGTHS = tuple(int(x) for x in os.environ.get("AMX_LENGTHS", "1024,2048,4096").split(","))
assert LENGTHS and len(set(LENGTHS)) == len(LENGTHS)
assert len(CASE["requests"]) == 1 and len(SOURCE_IDS) == 6843
assert all(0 < x <= 4096 for x in LENGTHS)
LOADS = int(os.environ.get("AMX_LENGTH_LOADS", "1"))
REPS = int(os.environ.get("AMX_LENGTH_REPS", "2"))
assert LOADS >= 1 and REPS >= 2
OUT_TOKENS = 1
DEST = ROOT / "reports/kda_system/a3b_allocator_pool_20261129" / (
    "pool_sweep_" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
)
DEST.mkdir(parents=True, exist_ok=False)
BASE_URL = "http://127.0.0.1:30000"
LOCK = ROOT / "reports/servegen_evaluation/.pipeline.lock"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n")
    temp.replace(path)


def get(path):
    with urllib.request.urlopen(BASE_URL + path, timeout=5) as response:
        return json.load(response)


def generate(control, load, phase, rep, length, slot):
    write_json(control, dict(
        case_id="L_B1", source_request=SOURCE_NAME, length=length,
        load=load, phase=phase, rep=rep, slot=slot, variant="B",
    ))
    rid = f"a3b_len_{load}_{phase}_{rep}_{length}_{slot}"
    body = dict(
        rid=[rid],
        input_ids=[SOURCE_IDS[:length]],
        sampling_params=dict(max_new_tokens=OUT_TOKENS, temperature=0, ignore_eos=True),
        stream=True,
    )
    request = urllib.request.Request(
        BASE_URL + "/generate",
        data=json.dumps(body, separators=(",", ":")).encode(),
        headers={"Content-Type": "application/json"},
    )
    final = None
    first_ms = None
    started = time.perf_counter_ns()
    with urllib.request.urlopen(request, timeout=900) as response:
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            item = raw[5:].strip()
            if item == b"[DONE]":
                break
            event = json.loads(item)
            if "error" in event:
                raise RuntimeError(str(event["error"]))
            if first_ms is None:
                first_ms = (time.perf_counter_ns() - started) / 1e6
            final = event
    elapsed_ms = (time.perf_counter_ns() - started) / 1e6
    assert first_ms is not None and final is not None
    info = final["meta_info"]
    assert info["id"] == rid
    assert info["prompt_tokens"] == length
    assert info["completion_tokens"] == OUT_TOKENS
    assert info.get("cached_tokens", 0) == 0
    output_ids = final["output_ids"]
    assert len(output_ids) == OUT_TOKENS
    return dict(load=load, phase=phase, rep=rep, length=length, slot=slot,
                variant="B", request_id=rid, output_ids=output_ids,
                ttft_ms=first_ms, e2e_ms=elapsed_ms)


source_paths = [
    HERE / "run_pool_sweep.py",
    HERE / "cpu_pool.cpp",
    HERE / "plan.json",
    PLUGIN / "pool_runtime.py",
    AUDIT / "scale_audit_plugin/profile_runtime.py",
    AUDIT / "scale_audit_plugin/sitecustomize.py",
    WORKSPACE / "runtime.py",
    WORKSPACE / "plugin/sitecustomize.py",
    WORKSPACE / "plugin/profile_runtime.py",
    PLUGIN / "sitecustomize.py",
    PLUGIN / "profile_runtime.py",
    BASE / "unified_runtime_baseline.py",
    BASE / "profile_plugin/profile_runtime.py",
    BASE / "kda_gpu_graph_baseline.cpp",
]
status = dict(
    complete=False,
    started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    model_revision=PLAN["model_revision"],
    image_digest="sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503",
    source_request=SOURCE_NAME,
    source_dataset_revision=PLAN.get("source_revision"),
    lengths=list(LENGTHS), loads=LOADS, reps=REPS,
    layer_id=1, cores=64, batch_size=1, output_tokens=OUT_TOKENS,
    quantization="BF16 UNQUANT, current MoE reusable workspace B",
    activation_allocator="bounded CPU pool, default glibc malloc settings",
    pool_binary_sha256=sha(ROOT / ".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so"),
    source_sha256={str(p.relative_to(ROOT)): sha(p) for p in source_paths},
    moe_binary_sha256=sha(ROOT / ".cache/moe_workspace_20261129/build/sgl_moe_workspace_20261129.so"),
    moe_source_sha256=sha(ROOT / ".cache/moe_workspace_20261129/src/moe.cpp"),
    kda_receipt=json.loads((ROOT / ".cache/torch_extensions/kda_gpu_graph_baseline_20261128/receipt.json").read_text()),
    conv_receipt=json.loads((ROOT / ".cache/torch_extensions/kda_short_conv_fused_v2_20261128/receipt.json").read_text()),
    runs=[], rows=[],
)
write_json(DEST / "status.json", status)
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
        status["affinity_cpus"] = cpus
        write_json(DEST / "status.json", status)
        all_output_ids = {length: set() for length in LENGTHS}
        for load in range(LOADS):
            run_dir = DEST / f"load_{load}"
            run_dir.mkdir()
            control = run_dir / "control.json"
            trace = run_dir / "layer_trace.jsonl"
            pool_trace = run_dir / "pool_trace.jsonl"
            log = run_dir / "server.log"
            write_json(control, dict(phase="startup", variant="B", load=load,
                                     length=0, rep=-1, slot="startup"))
            trace.write_text("")
            env = {
                **os.environ,
                "LD_PRELOAD": "",
                "PYTHONPATH": str(PLUGIN),
                "AMX_POOL_PROFILE": "1",
                "AMX_POOL_TRACE": str(pool_trace),
                "AMX_POOL_PLAN_FILE": str(HERE / "plan.json"),
                "AMX_POOL_MAX_BYTES": str(2 << 30),
                "AMX_MOE_WORKSPACE_PROFILE": "1",
                "AMX_KDA_LAYER_PROFILE": "0",
                "AMX_KDA_UNIFIED_PLUGIN": "0",
                "AMX_UNIFIED_CORE": "gpu_graph_baseline",
                "AMX_UNIFIED_SHADOW": "0",
                "AMX_UNIFIED_PROFILE": "0",
                "AMX_LAYER_PROFILE_CONTROL": str(control),
                "AMX_LAYER_PROFILE_OUTPUT": str(trace),
                "AMX_LAYER_PROFILE_ID": "1",
                "AMX_MOE_VARIANT_CONTROL": str(control),
                "AMX_MOE_WORKSPACE_MAX_TOKENS": "4096",
                "SGLANG_CPU_OMP_THREADS_BIND": ",".join(map(str, cpus)),
                "OPENBLAS_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "false",
                "SGLANG_DIAG_BYPASS_HEALTH_GENERATE": "1",
            }
            for key in ("OMP_PLACES", "OMP_PROC_BIND", "OMP_WAIT_POLICY",
                        "AMX_DIAG_CONTROL", "AMX_UNIFIED_TRACE",
                        "MALLOC_MMAP_THRESHOLD_", "MALLOC_TRIM_THRESHOLD_"):
                env.pop(key, None)
            allocator_mode = os.environ.get("AMX_SCALE_ALLOCATOR_MODE", "default")
            if allocator_mode == "heap":
                env["MALLOC_MMAP_THRESHOLD_"] = "134217728"
                env["MALLOC_TRIM_THRESHOLD_"] = "1073741824"
            elif allocator_mode != "default":
                raise ValueError(f"Invalid allocator mode {allocator_mode}")
            run = dict(load=load, complete=False, rows=[], warmups=[],
                       allocator_mode="bounded_pool", plan=sha(HERE / "plan.json"))
            status["runs"].append(run)
            status["active"] = dict(load=load, phase="startup")
            write_json(DEST / "status.json", status)
            server = None
            try:
                with log.open("w") as stream:
                    server = subprocess.Popen(
                        command, cwd=ROOT, env=env, stdout=stream,
                        stderr=subprocess.STDOUT, start_new_session=True,
                    )
                run["server_pid"] = server.pid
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
                        break
                    except Exception:
                        if time.monotonic() > deadline:
                            raise RuntimeError("Server readiness timeout")
                        time.sleep(5)
                run["ready_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                write_json(DEST / "status.json", status)
                time.sleep(10)
                for warmup in range(2):
                    order = LENGTHS if warmup % 2 == 0 else tuple(reversed(LENGTHS))
                    for length in order:
                        status["active"] = dict(load=load, phase="warmup", rep=warmup, length=length)
                        write_json(DEST / "status.json", status)
                        row = generate(control, load, "warmup", warmup, length, "warmup")
                        run["warmups"].append(row)
                        write_json(DEST / "status.json", status)
                for rep in range(REPS):
                    order = LENGTHS if (load + rep) % 2 == 0 else tuple(reversed(LENGTHS))
                    for length in order:
                        for slot in ("A1", "A2"):
                            status["active"] = dict(load=load, phase="measurement", rep=rep,
                                                    length=length, slot=slot)
                            write_json(DEST / "status.json", status)
                            row = generate(control, load, "measurement", rep, length, slot)
                            run["rows"].append(row)
                            status["rows"].append(row)
                            all_output_ids[length].add(tuple(row["output_ids"]))
                            write_json(DEST / "status.json", status)
                            print("A3B_LENGTH", load, rep, length, slot,
                                  round(row["e2e_ms"], 2), flush=True)

                traces = [json.loads(s) for s in trace.read_text().splitlines() if s.strip()]
                pool_traces = [json.loads(s) for s in pool_trace.read_text().splitlines() if s.strip()]
                measured_pool = [x for x in pool_traces if x["control"]["phase"] == "measurement"]
                assert len(measured_pool) == REPS * len(LENGTHS) * 2, len(measured_pool)
                run["pool_records"] = len(measured_pool)
                measured = [x for x in traces if x["control"]["phase"] == "measurement"]
                assert len(measured) == REPS * len(LENGTHS) * 2, len(measured)
                indexed = {(x["control"]["rep"], x["control"]["length"], x["control"]["slot"]): x
                           for x in measured}
                assert len(indexed) == len(measured)
                ptrs = set()
                for row in run["rows"]:
                    key = (row["rep"], row["length"], row["slot"])
                    layer = indexed[key]
                    assert layer["mode"] == "EXTEND" and layer["tokens"] == row["length"]
                    assert layer["batch_size"] == 1
                    assert layer["operator_calls"] == 1 and layer["moe_cpu_calls"] == 1
                    assert layer["moe_workspace"]["variant"] == "B"
                    assert layer["moe_workspace"]["reserve_count"] == 1
                    assert layer["moe_backend"]["experts_amx"]
                    assert layer["operator_phase_ms"]["recurrence"] > 0
                    assert layer["layer_ns"]["total"] > 0
                    ptrs.add((layer["moe_workspace"]["ids_ptr"],
                              layer["moe_workspace"]["data_ptr"]))
                assert len(ptrs) == 1
                run["workspace_ptrs"] = list(ptrs)[0]
                run["measured_trace_records"] = len(measured)
                run["complete"] = True
                write_json(DEST / "status.json", status)
            finally:
                if server is not None and server.poll() is None:
                    os.killpg(server.pid, signal.SIGTERM)
                    try:
                        server.wait(timeout=45)
                    except subprocess.TimeoutExpired:
                        os.killpg(server.pid, signal.SIGKILL)
                        server.wait()
        assert all(len(x) == 1 for x in all_output_ids.values()), all_output_ids
        status["outputs_by_length"] = {str(k): list(next(iter(v))) for k, v in all_output_ids.items()}
        status["complete"] = True
        status["active"] = None
        status["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        write_json(DEST / "status.json", status)
    except BaseException as error:
        status["error"] = repr(error)
        write_json(DEST / "status.json", status)
        raise
print("A3B_POOL_SWEEP_COMPLETE", DEST, flush=True)
