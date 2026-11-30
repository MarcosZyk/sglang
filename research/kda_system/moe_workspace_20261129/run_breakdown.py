"""Selected A3B prefill MoE internal phase A1/B/A2 diagnostic in Docker."""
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
SOURCE = ROOT / "research/kda_system/gpu_graph_cpu_baseline_20261128"
PLUGIN = HERE / "breakdown_plugin"
CAMPAIGN = ROOT / "reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4"
PLAN = json.loads((CAMPAIGN / "plan.json").read_text())
PAYLOAD = json.loads((CAMPAIGN / "payload.json").read_text())
DEST = ROOT / "reports/kda_system/moe_workspace_20261129" / (
    "a3b_breakdown_" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
)
DEST.mkdir(parents=True, exist_ok=False)
BASE_URL = "http://127.0.0.1:30000"
LOADS = int(os.environ.get("AMX_MOE_BREAKDOWN_LOADS", "1"))
REPS = int(os.environ.get("AMX_MOE_BREAKDOWN_REPS", "6"))
TOKEN_LIMIT = int(os.environ.get("AMX_MOE_BREAKDOWN_TOKENS", "1024"))
MAX_TOKENS = int(os.environ.get("AMX_MOE_WORKSPACE_MAX_TOKENS", "4096"))
CASE = next(x for x in PLAN["cases"] if x["case_id"] == "M_B1")
assert LOADS >= 1 and REPS >= 1 and 1 <= TOKEN_LIMIT <= MAX_TOKENS
assert len(CASE["requests"]) == 1
ORDER = ("A1", "B", "A2")
OUTPUT_TOKENS = 1
LOCK = ROOT / "reports/servegen_evaluation/.pipeline.lock"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def get(path):
    with urllib.request.urlopen(BASE_URL + path, timeout=5) as response:
        return json.load(response)


def generate(control, load, phase, rep, variant):
    name = CASE["requests"][0]
    ids = PAYLOAD[name]["input_ids"][:TOKEN_LIMIT]
    write_json(control, dict(
        case_id="M_B1", load=load, phase=phase, rep=rep, variant=variant
    ))
    body = dict(
        rid=[f"moe_workspace_{load}_{phase}_{rep}_{variant}"],
        input_ids=[ids],
        sampling_params=dict(max_new_tokens=OUTPUT_TOKENS, temperature=0, ignore_eos=True),
        stream=True,
    )
    request = urllib.request.Request(
        BASE_URL + "/generate",
        data=json.dumps(body, separators=(",", ":")).encode(),
        headers={"Content-Type": "application/json"},
    )
    final = None
    first_ms = None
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
            if first_ms is None:
                first_ms = (time.perf_counter_ns() - start) / 1e6
            final = item
    elapsed_ms = (time.perf_counter_ns() - start) / 1e6
    assert final is not None and first_ms is not None
    info = final["meta_info"]
    assert info["id"] == body["rid"][0]
    assert info["prompt_tokens"] == len(ids)
    assert info["completion_tokens"] == OUTPUT_TOKENS
    assert info.get("cached_tokens", 0) == 0
    output_ids = final["output_ids"]
    assert len(output_ids) == OUTPUT_TOKENS
    return dict(
        load=load, phase=phase, rep=rep, variant=variant,
        case_id="M_B1", input_tokens=len(ids), output_ids=output_ids,
        ttft_ms=first_ms, e2e_ms=elapsed_ms,
    )


source_paths = [
    HERE / "build_extension.py", HERE / "build_breakdown_extension.py",
    HERE / "test_breakdown_extension.py", HERE / "runtime.py", HERE / "run_breakdown.py",
    PLUGIN / "sitecustomize.py", PLUGIN / "profile_runtime.py",
    SOURCE / "unified_runtime_baseline.py",
    SOURCE / "profile_plugin/profile_runtime.py",
    SOURCE / "kda_gpu_graph_baseline.cpp",
]
status = dict(
    complete=False,
    started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    case_id="M_B1", input_tokens=TOKEN_LIMIT, output_tokens=OUTPUT_TOKENS,
    layer_id=1, loads=LOADS, repetitions=REPS, order=list(ORDER),
    image_digest="sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503",
    model_revision=PLAN["model_revision"],
    source_sha256={str(x.relative_to(ROOT)): sha(x) for x in source_paths},
    moe_source_sha256=sha(ROOT / ".cache/moe_workspace_breakdown_20261129/src/moe.cpp"),
    moe_binary_sha256=sha(ROOT / ".cache/moe_workspace_breakdown_20261129/build/sgl_moe_workspace_breakdown_20261129.so"),
    rows=[], warmups=[], runs=[],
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
        for load in range(LOADS):
            run_dir = DEST / f"load_{load}"
            run_dir.mkdir()
            control = run_dir / "control.json"
            trace = run_dir / "layer_trace.jsonl"
            log = run_dir / "server.log"
            write_json(control, dict(
                case_id="M_B1", load=load, phase="startup", rep=-1, variant="A1"
            ))
            trace.write_text("")
            env = {
                **os.environ,
                "LD_PRELOAD": "",
                "PYTHONPATH": str(PLUGIN),
                "AMX_MOE_WORKSPACE_BREAKDOWN": "1",
                "AMX_KDA_LAYER_PROFILE": "0",
                "AMX_KDA_UNIFIED_PLUGIN": "0",
                "AMX_UNIFIED_CORE": "gpu_graph_baseline",
                "AMX_UNIFIED_SHADOW": "0",
                "AMX_UNIFIED_PROFILE": "0",
                "AMX_LAYER_PROFILE_CONTROL": str(control),
                "AMX_LAYER_PROFILE_OUTPUT": str(trace),
                "AMX_LAYER_PROFILE_ID": "1",
                "AMX_MOE_VARIANT_CONTROL": str(control),
                "AMX_MOE_WORKSPACE_MAX_TOKENS": str(MAX_TOKENS),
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
            server = None
            run_info = dict(load=load, complete=False, rows=[], warmups=[])
            status["runs"].append(run_info)
            status["active"] = dict(load=load, phase="startup")
            write_json(DEST / "status.json", status)
            try:
                with log.open("w") as stream:
                    server = subprocess.Popen(
                        command, cwd=ROOT, env=env, stdout=stream,
                        stderr=subprocess.STDOUT, start_new_session=True,
                    )
                run_info["server_pid"] = server.pid
                deadline = time.monotonic() + 900
                while True:
                    if server.poll() is not None:
                        raise RuntimeError(f"Server exited during startup: {server.returncode}")
                    try:
                        model_info = get("/get_model_info")
                        server_info = get("/server_info")
                        assert model_info["model_type"] == "kimi_linear"
                        assert server_info["device"] == "cpu"
                        assert server_info["disable_radix_cache"]
                        break
                    except Exception:
                        if time.monotonic() > deadline:
                            raise RuntimeError("Server readiness timeout")
                        time.sleep(5)
                run_info["ready_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                write_json(DEST / "status.json", status)
                time.sleep(10)
                for warmup in range(2):
                    for variant in ("A1", "B"):
                        status["active"] = dict(load=load, phase="warmup", rep=warmup, variant=variant)
                        write_json(DEST / "status.json", status)
                        row = generate(control, load, "warmup", warmup, variant)
                        run_info["warmups"].append(row)
                        status["warmups"].append(row)
                        write_json(DEST / "status.json", status)
                for rep in range(REPS):
                    for variant in ORDER:
                        status["active"] = dict(load=load, phase="measurement", rep=rep, variant=variant)
                        write_json(DEST / "status.json", status)
                        row = generate(control, load, "measurement", rep, variant)
                        run_info["rows"].append(row)
                        status["rows"].append(row)
                        write_json(DEST / "status.json", status)
                        print("MOE_WORKSPACE_BREAKDOWN", load, rep, variant, round(row["e2e_ms"], 2), flush=True)

                traces = [json.loads(s) for s in trace.read_text().splitlines() if s.strip()]
                measured = [x for x in traces if x["control"]["phase"] == "measurement"]
                assert len(measured) == REPS * len(ORDER), (len(measured), REPS)
                measured.sort(key=lambda x: (x["control"]["rep"], ORDER.index(x["control"]["variant"])))
                ptrs = set()
                outputs = set()
                for row, layer in zip(run_info["rows"], measured):
                    c = layer["control"]
                    assert (row["rep"], row["variant"]) == (c["rep"], c["variant"])
                    assert layer["mode"] == "EXTEND" and layer["tokens"] == TOKEN_LIMIT
                    assert layer["operator_calls"] == 1 and layer["moe_cpu_calls"] == 1
                    assert layer["moe_workspace"]["variant"] == row["variant"]
                    assert layer["moe_workspace"]["reserve_count"] == 1
                    phases = layer["moe_internal_ms"]
                    assert abs(sum(phases[name] for name in (
                        "setup_and_init", "sort_and_align", "workspace_prepare",
                        "gemm1_and_activation", "gemm2_and_route_weight",
                        "topk_reduce", "dispatch_other")) - phases["operator_total"]) < 0.01
                    assert phases["cpp_wrapper_total"] >= phases["operator_total"]
                    assert layer["moe_workspace"]["ids_bytes"] > 0
                    assert layer["moe_workspace"]["data_bytes"] > 0
                    assert layer["moe_backend"]["experts_amx"]
                    assert layer["operator_phase_ms"]["recurrence"] > 0
                    ptrs.add((layer["moe_workspace"]["ids_ptr"], layer["moe_workspace"]["data_ptr"]))
                    outputs.add(tuple(row["output_ids"]))
                assert len(ptrs) == 1, ptrs
                assert len(outputs) == 1, outputs
                run_info["trace_records"] = len(traces)
                run_info["measured_trace_records"] = len(measured)
                run_info["workspace_ptrs"] = list(ptrs)[0]
                run_info["workspace_bytes"] = dict(
                    ids=measured[0]["moe_workspace"]["ids_bytes"],
                    data=measured[0]["moe_workspace"]["data_bytes"],
                )
                run_info["outputs_equal"] = True
                run_info["complete"] = True
                write_json(DEST / "status.json", status)
            finally:
                if server is not None and server.poll() is None:
                    os.killpg(server.pid, signal.SIGTERM)
                    try:
                        server.wait(timeout=45)
                    except subprocess.TimeoutExpired:
                        os.killpg(server.pid, signal.SIGKILL)
                        server.wait()
        status["complete"] = True
        status["active"] = None
        status["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        write_json(DEST / "status.json", status)
    except BaseException as error:
        status["error"] = repr(error)
        write_json(DEST / "status.json", status)
        raise
print("MOE_WORKSPACE_BREAKDOWN_COMPLETE", DEST, flush=True)
