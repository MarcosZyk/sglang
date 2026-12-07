"""In-situ selected KDA decoder layer prefill profile for the GPU-flow CPU baseline."""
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
SOURCE = ROOT / "research/kda_system/gpu_graph_cpu_baseline_20261128"
PLUGIN = ROOT / "research/kda_system/moe_phase_profile_20261129/plugin"
CAMPAIGN = ROOT / "reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4"
PLAN = json.loads((CAMPAIGN / "plan.json").read_text())
PAYLOAD = json.loads((CAMPAIGN / "payload.json").read_text())
DEST = ROOT / "reports/kda_system/moe_phase_profile_20261129" / ("a3b_moe_phase_" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
DEST.mkdir(parents=True, exist_ok=False)
BASE_URL = "http://127.0.0.1:30000"
CONTROL = DEST / "control.json"
TRACE = DEST / "layer_trace.jsonl"
STATUS = DEST / "status.json"
LOG = DEST / "server.log"
CASES = ("M_B1",)
REPS = 6
TOKEN_LIMIT = int(os.environ.get("AMX_LAYER_TOKEN_LIMIT", "0"))
assert TOKEN_LIMIT >= 0
OUTPUT_TOKENS = 1
server = None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def get(path):
    with urllib.request.urlopen(BASE_URL + path, timeout=5) as response:
        return json.load(response)


def generate(case_id, phase, rep, output_tokens):
    case = next(x for x in PLAN["cases"] if x["case_id"] == case_id)
    names = case["requests"]
    write_json(CONTROL, dict(case_id=case_id, phase=phase, rep=rep))
    body = dict(
        rid=[f"unified_profile_{phase}_{case_id}_r{rep}_{name}" for name in names],
        input_ids=[PAYLOAD[name]["input_ids"][:TOKEN_LIMIT] if TOKEN_LIMIT
                   else PAYLOAD[name]["input_ids"] for name in names],
        sampling_params=dict(
            max_new_tokens=output_tokens, temperature=0, ignore_eos=True
        ),
        stream=True,
    )
    request = urllib.request.Request(
        BASE_URL + "/generate",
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
            item = json.loads(event)
            if "error" in item:
                raise RuntimeError(str(item["error"]))
            final[item["index"]] = item
    outputs = []
    for i, name in enumerate(names):
        item = final[i]
        assert item is not None, name
        info = item["meta_info"]
        assert info["id"] == body["rid"][i]
        assert info["prompt_tokens"] == len(body["input_ids"][i])
        assert info["completion_tokens"] == output_tokens
        assert info.get("cached_tokens", 0) == 0
        ids = item["output_ids"]
        assert len(ids) == output_tokens
        outputs.append(dict(
            request=name, output_ids=ids,
            output_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        ))
    return dict(
        case_id=case_id, phase=phase, rep=rep, output_tokens=output_tokens,
        elapsed_ms=(time.perf_counter_ns() - start) / 1e6,
        requests=outputs,
    )


status = dict(
    complete=False,
    started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    layer_id=1, core="gpu_graph_baseline", shadow=False,
    cases=list(CASES), repetitions=REPS, input_token_limit=TOKEN_LIMIT,
    output_tokens=OUTPUT_TOKENS,
    warmups=[], rows=[], trace=None,
    source_sha256={
        str(path.relative_to(ROOT)): sha(path) for path in (
            SOURCE/"kda_gpu_graph_baseline.cpp",
            ROOT/"research/kda_system/gpu_naive_port_v5_20261111/kda_gpu_port_v5.cpp",
            ROOT/"research/kda_system/gate_prealloc_20261128/direct_short_conv_fused_v2.cpp",
            SOURCE/"unified_runtime_baseline.py",
            SOURCE/"profile_plugin/profile_runtime.py",
            PLUGIN/"profile_runtime.py", PLUGIN/"sitecustomize.py",
            Path(__file__),
        )
    },
    binary_receipt=json.loads(
        (ROOT/".cache/torch_extensions/kda_gpu_graph_baseline_20261128/receipt.json").read_text()
    ),
    conv_binary_receipt=json.loads(
        (ROOT/".cache/torch_extensions/kda_short_conv_fused_v2_20261128/receipt.json").read_text()
    ),
    model_revision=PLAN["model_revision"],
    image_digest="sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503",
    moe_profile_binary_sha256=sha(ROOT/".cache/moe_phase_profile_20261129/build/sgl_moe_phase_20261129.so"),
    moe_profile_source_sha256=sha(ROOT/".cache/moe_phase_profile_20261129/src/moe.cpp"),
    moe_profile_builder_sha256=sha(ROOT/"research/kda_system/moe_phase_profile_20261129/build_extension.py"),
)
write_json(STATUS, status)
write_json(CONTROL, dict(case_id="startup", phase="startup", rep=-1))
TRACE.write_text("")
try:
    with (ROOT/"reports/servegen_evaluation/.pipeline.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            get("/get_model_info")
        except Exception:
            pass
        else:
            raise RuntimeError("Port 30000 is occupied")
        sglang_dir = Path(importlib.util.find_spec("sglang").origin).parent
        for rel, digest in PLAN["sglang_source_sha256"].items():
            assert sha(sglang_dir/rel) == digest, rel
        sys.path.insert(0, str(ROOT/"research/kda_system"))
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
            "AMX_KDA_UNIFIED_PLUGIN": "0",
            "AMX_UNIFIED_CORE": "gpu_graph_baseline",
            "AMX_UNIFIED_SHADOW": "0",
            "AMX_UNIFIED_PROFILE": "0",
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
        status["command"] = command
        status["affinity_cpus"] = cpus
        write_json(STATUS, status)
        with LOG.open("w") as stream:
            server = subprocess.Popen(
                command, cwd=ROOT, env=env, stdout=stream,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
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
                break
            except Exception:
                if time.monotonic() > deadline:
                    raise RuntimeError("Server readiness timeout")
                time.sleep(5)
        status["ready_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        write_json(STATUS, status)

        # Startup health generation can continue briefly after readiness.
        time.sleep(10)
        for warmup in range(2):
            for case_id in CASES:
                status["active"] = dict(phase="warmup", case_id=case_id, rep=warmup)
                write_json(STATUS, status)
                row = generate(case_id, "warmup", warmup, OUTPUT_TOKENS)
                status["warmups"].append(row)
                write_json(STATUS, status)

        for rep in range(REPS):
            order = CASES if rep % 2 == 0 else tuple(reversed(CASES))
            for case_id in order:
                status["active"] = dict(phase="measurement", case_id=case_id, rep=rep)
                write_json(STATUS, status)
                row = generate(case_id, "measurement", rep, OUTPUT_TOKENS)
                status["rows"].append(row)
                write_json(STATUS, status)
                print("GPU_FLOW_BASELINE_LAYER_PROFILE", rep, case_id, round(row["elapsed_ms"], 1), flush=True)

        traces = [json.loads(x) for x in TRACE.read_text().splitlines() if x.strip()]
        measured = [x for x in traces if x["control"]["phase"] == "measurement"]
        assert measured
        for row in measured:
            assert row["layer_id"] == 1 and row["operator_calls"] == 1, row
            assert row["moe_cpu_calls"] == 1, row
            assert row["moe_internal_ms"]["operator_total"] > 0, row
            assert abs(sum(v for k,v in row["moe_internal_ms"].items() if k not in ("operator_total", "cpp_wrapper_total")) - row["moe_internal_ms"]["operator_total"]) < 0.01, row
            assert row["moe_internal_ms"]["cpp_wrapper_total"] >= row["moe_internal_ms"]["operator_total"], row
            assert row["moe_backend"]["experts_quant_method"] == "UnquantizedFusedMoEMethod", row
            assert all(row["moe_backend"][name] for name in
                       ("experts_amx", "shared_gate_up_amx", "shared_down_amx", "router_amx")), row
            assert row["layer_ns"]["total"] > 0 and row["attention_ns"]["operator_wall"] > 0
            assert all(row["operator_phase_ms"][name] > 0 for name in
                       ("short_conv", "gate_beta", "recurrence", "gated_norm"))
        counts = {}
        for case_id in CASES:
            for rep in range(REPS):
                cohort = [x for x in measured if x["control"]["case_id"] == case_id
                          and x["control"]["rep"] == rep]
                modes = [x["mode"] for x in cohort]
                expected_prefills = 1 if case_id == "M_B1" else 2
                assert modes.count("EXTEND") == expected_prefills, (case_id, rep, modes)
                assert modes.count("DECODE") == OUTPUT_TOKENS - 1, (case_id, rep, modes)
                counts[f"{case_id}_r{rep}"] = dict(prefill=expected_prefills,
                                                 decode=OUTPUT_TOKENS-1)
        for case_id in CASES:
            output_groups = [
                [x["output_sha256"] for x in row["requests"]]
                for row in status["rows"] if row["case_id"] == case_id
            ]
            assert len(output_groups) == REPS and all(x == output_groups[0] for x in output_groups)
        status["trace"] = dict(
            records=len(traces), measured_records=len(measured),
            counts=counts, all_selected_operator_calls_once=True,
            outputs_stable_across_repetitions=True,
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
    if server is not None and server.poll() is None:
        os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(timeout=45)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()
print("GPU_FLOW_BASELINE_LAYER_PROFILE_COMPLETE", len(status["rows"]), flush=True)
