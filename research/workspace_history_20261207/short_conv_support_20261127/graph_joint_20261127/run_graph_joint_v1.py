"""A3B paired joint gate/core graph profile with a common optimized convolution.

Runs only in the AMX Docker container. This is an opt-in diagnostic; its
instrumented clocks do not replace the unprofiled seven-metric campaign.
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
SOURCE = ROOT / "reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4"
CASE_ID = os.environ.get("AMX_JOINT_CASE", "M_B4_equal")
assert CASE_ID in ("M_B4_equal", "M_B1")
DEST = ROOT / f"reports/kda_system/short_conv_support_20261127/graph_joint_{CASE_ID}_v1"
RUNTIME = ROOT / "research/kda_system/short_conv_support_20261127/graph_joint_20261127/graph_joint_runtime_v1.py"
PLAN = json.loads((SOURCE / "plan.json").read_text())
PAYLOAD = json.loads((SOURCE / "payload.json").read_text())
SOURCE_MANIFEST = json.loads((SOURCE / "manifest.json").read_text())
CASE = next(item for item in PLAN["cases"] if item["case_id"] == CASE_ID)
LABELS = ("reference_A", "reference_B", "gate_only", "core_only", "joint")
ORDERS = (
    ("reference_A", "gate_only", "core_only", "joint", "reference_B"),
    ("reference_B", "joint", "core_only", "gate_only", "reference_A"),
    ("reference_A", "core_only", "joint", "gate_only", "reference_B"),
)
BASE_URL = "http://127.0.0.1:30000"
server = None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


assert SOURCE_MANIFEST["complete"]
assert sha(SOURCE / "plan.json") == SOURCE_MANIFEST["plan_sha256"]
assert set(PLAN["labels"]) <= set(LABELS)
assert all(PAYLOAD[name]["output_tokens"] == 128 for name in CASE["requests"])
for name, digest in SOURCE_MANIFEST["plugin_sha256"].items():
    assert sha(SOURCE / "plugin" / name) == digest, name
for receipt in SOURCE_MANIFEST["conv_binaries"].values():
    assert sha(ROOT / receipt["source"]) == receipt["source_sha256"]
    assert sha(ROOT / receipt["binary"]) == receipt["binary_sha256"]
sglang_dir = Path(importlib.util.find_spec("sglang").origin).parent
for rel, digest in PLAN["sglang_source_sha256"].items():
    assert sha(sglang_dir / rel) == digest, rel
model_receipt = json.loads((ROOT / "reports/kimi_linear_e2e/model_receipt.json").read_text())
assert model_receipt["complete"] and model_receipt["revision"] == PLAN["model_revision"]
for name, item in model_receipt["files"].items():
    assert (ROOT / "models/Kimi-Linear-48B-A3B-Instruct" / name).stat().st_size == item["size"]

DEST.mkdir(parents=True, exist_ok=False)
shutil.copy2(SOURCE / "plan.json", DEST / "source_plan.json")
shutil.copytree(
    SOURCE / "plugin", DEST / "plugin",
    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
)
shutil.copy2(RUNTIME, DEST / "plugin/full_revalidation_runtime.py")
write(DEST / "profile_manifest.json", dict(
    complete=True,
    utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    source_campaign=str(SOURCE.relative_to(ROOT)),
    source_plan_sha256=sha(SOURCE / "plan.json"),
    source_manifest_sha256=sha(SOURCE / "manifest.json"),
    source_payload_sha256=sha(SOURCE / "payload.json"),
    runner_sha256=sha(__file__),
    runtime_sha256=sha(RUNTIME),
    plugin_sha256={p.name: sha(p) for p in sorted((DEST / "plugin").glob("*.py"))},
    selection=dict(case=CASE, layer=1, repetitions=len(ORDERS), order=ORDERS),
    note="One-server five-arm diagnostic timing. Do not substitute for the unprofiled campaign."
))
STATUS_PATH = DEST / "status.json"
CONTROL = DEST / "control.json"
status = dict(
    complete=False,
    started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    active="starting",
    rows=[],
    warmups=[],
    server=None,
)


def save():
    write(STATUS_PATH, status)


def set_control(label, measurement, profile):
    write(CONTROL, dict(
        label=label, measurement=measurement, profile=profile, geometry=True,
        verify_gate=(not profile and label in ("gate_only", "joint"))
    ))


def get(endpoint):
    with urllib.request.urlopen(BASE_URL + endpoint, timeout=5) as response:
        return json.load(response)


def generate(case, label, measurement, profile, output_tokens_override=None):
    set_control(label, measurement, profile)
    names = case["requests"]
    requests = [PAYLOAD[name] for name in names]
    assert len({row["output_tokens"] for row in requests}) == 1
    output_tokens = (
        requests[0]["output_tokens"]
        if output_tokens_override is None else output_tokens_override
    )
    assert 1 <= output_tokens <= requests[0]["output_tokens"]
    body = dict(
        rid=[measurement + "_" + name for name in names],
        input_ids=[row["input_ids"] for row in requests],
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
    first = [None] * len(names)
    finished = [None] * len(names)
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
            info = item.get("meta_info", {})
            assert info["id"] == body["rid"][index]
            if info.get("completion_tokens", 0) and first[index] is None:
                first[index] = now
            final[index] = item
            if info.get("finish_reason") is not None:
                assert finished[index] is None
                finished[index] = now
    outputs = []
    for i, (name, source) in enumerate(zip(names, requests)):
        assert first[i] is not None and finished[i] is not None and final[i] is not None
        info = final[i]["meta_info"]
        assert info["prompt_tokens"] == source["input_tokens"]
        assert info["completion_tokens"] == output_tokens
        assert info.get("cached_tokens", 0) == 0
        ids = final[i]["output_ids"]
        assert len(ids) == output_tokens
        outputs.append(dict(
            request=name,
            input_tokens=source["input_tokens"],
            output_tokens=output_tokens,
            ttft_ms=first[i] / 1e6,
            e2e_ms=finished[i] / 1e6,
            output_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        ))
    row = dict(
        case=case["case_id"],
        label=label,
        measurement=measurement,
        profile=profile,
        elapsed_ms=max(item["e2e_ms"] for item in outputs),
        requests=outputs,
    )
    with (DEST / "cohorts.jsonl").open("a") as file:
        file.write(json.dumps(row, separators=(",", ":")) + "\n")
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
    raise KeyboardInterrupt("Layer profile interrupted")


signal.signal(signal.SIGTERM, interrupted)
signal.signal(signal.SIGINT, interrupted)
save()
try:
    with (ROOT / "reports/servegen_evaluation/.pipeline.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            get("/get_model_info")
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
            "PYTHONPATH": str(DEST / "plugin"),
            "AMX_KIMI_CPU_PLUGIN": "1",
            "AMX_KIMI_KDA_VARIANT": "baseline",
            "SGLANG_CPU_OMP_THREADS_BIND": ",".join(map(str, cpus)),
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "AMX_KIMI_AFFINITY_PATH": str(DEST / "affinity.json"),
            "AMX_DIAG_CONTROL": str(CONTROL),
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
        command = [sys.executable] + PLAN["original_command"][1:]
        set_control("reference_A", "loading", False)
        status["active"] = "loading"
        status["server"] = dict(
            command=command,
            environment={
                key: value for key, value in env.items()
                if key.startswith(("AMX_", "OMP_", "MKL_", "SGLANG_"))
            },
        )
        save()
        with (DEST / "server.log").open("w") as log:
            server = subprocess.Popen(
                command, cwd=ROOT, env=env, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True
            )
            status["server"]["pid"] = server.pid
            save()
            deadline = time.monotonic() + 900
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"Server exit before ready: {server.returncode}")
                try:
                    info = get("/get_model_info")
                    state = get("/server_info")
                    assert info["model_type"] == "kimi_linear"
                    assert not info["has_image_understanding"]
                    assert state["device"] == "cpu"
                    assert state["max_running_requests"] == 8
                    assert state["disable_radix_cache"]
                    status["server"]["model_info"] = dict(
                        model_type=info["model_type"],
                        version=state.get("version"),
                        device=state["device"],
                        max_running_requests=state["max_running_requests"],
                    )
                    break
                except Exception:
                    if time.monotonic() > deadline:
                        raise RuntimeError("Server readiness timeout")
                    time.sleep(5)
            warm = dict(
                case_id="warmup1024",
                requests=[PLAN["warmup_request"]],
            )
            for label in LABELS:
                status["active"] = dict(phase="generic_warmup", label=label)
                save()
                row = generate(
                    warm, label, f"warmup1024_{label}", False,
                    output_tokens_override=8
                )
                status["warmups"].append(row)
                save()
            affinity = json.loads((DEST / "affinity.json").read_text())
            assert affinity["complete"]
            assert sorted(affinity["worker_cpus"]) == sorted(cpus)
            assert all(n == 1 for n in affinity["worker_affinity_counts"])
            status["server"]["affinity"] = dict(
                complete=True, one_cpu_per_worker=True, workers=len(cpus)
            )
            save()
            for label in LABELS:
                status["active"] = dict(phase="shape_warmup", label=label)
                save()
                row = generate(
                    CASE, label, f"shape_warmup_{CASE_ID}_{label}",
                    False, output_tokens_override=8
                )
                status["warmups"].append(row)
                save()
            for rep, order in enumerate(ORDERS):
                for label in order:
                    measurement = f"profile_{CASE_ID}_r{rep}_{label}"
                    status["active"] = dict(
                        phase="profile", rep=rep, label=label
                    )
                    save()
                    row = generate(CASE, label, measurement, True)
                    row["rep"] = rep
                    status["rows"].append(row)
                    save()
                    print(
                        "LAYER1_PROFILE", rep, label,
                        round(row["elapsed_ms"], 2), "ms", flush=True
                    )
        stop_server()
        profiles = [
            json.loads(line)
            for line in (DEST / "profile.jsonl").read_text().splitlines()
            if line.strip()
        ]
        geometries = [
            json.loads(line)
            for line in (DEST / "geometry.jsonl").read_text().splitlines()
            if line.strip()
        ]
        profile_map = {}
        geometry_map = {}
        for line in profiles:
            profile_map.setdefault(line["measurement"], []).append(line)
        for line in geometries:
            geometry_map.setdefault(line["measurement"], []).append(line)
        checks = []
        for rep in range(len(ORDERS)):
            arms = {
                row["label"]: row for row in status["rows"] if row["rep"] == rep
            }
            assert set(arms) == set(LABELS)
            a = [x["output_sha256"] for x in arms["reference_A"]["requests"]]
            b = [x["output_sha256"] for x in arms["reference_B"]["requests"]]
            gate = [x["output_sha256"] for x in arms["gate_only"]["requests"]]
            core = [x["output_sha256"] for x in arms["core_only"]["requests"]]
            joint = [x["output_sha256"] for x in arms["joint"]["requests"]]
            assert a == b, ("baseline output mismatch", rep)
            assert a == gate, ("gate-only output mismatch", rep)
            assert core == joint, ("joint output mismatch against core-only", rep)
            shapes = {}
            dispatch = {}
            for label, row in arms.items():
                measurement = row["measurement"]
                p = profile_map[measurement]
                g = geometry_map[measurement]
                assert len(p) == len(g) and len(p) == (129 if CASE_ID == "M_B4_equal" else 128)
                assert all(item["layer1_calls"] == 1 for item in p)
                assert all(item["layer1_core_calls"] == 1 for item in p)
                assert all(item["layer1_calls"] == 1 for item in g)
                assert all(sum(item["conv_dispatch"].values()) == 20 for item in g)
                keys = {
                    key for item in g for key in item["conv_dispatch"]
                }
                assert keys == {"prefill_direct", "decode_interleaved_v5"}, (
                    measurement, keys
                )
                dispatch[label] = {
                    key: sum(item["conv_dispatch"].get(key, 0) for item in g)
                    for key in sorted(keys)
                }
                shapes[label] = [
                    (
                        item["mode"], item["tokens"], item["batch_size"],
                        tuple(item.get("seq_lens_cpu", [])),
                        tuple(item.get("extend_seq_lens_cpu", [])),
                        tuple(item.get("extend_prefix_lens_cpu", [])),
                    )
                    for item in g
                ]
            baseline_geometry_match = (
                shapes["reference_A"] == shapes["reference_B"]
            )
            checks.append(dict(
                rep=rep,
                baseline_output_match=True,
                baseline_geometry_match=baseline_geometry_match,
                candidate_geometry_match=all(
                    shapes["reference_A"] == shapes[label]
                    for label in ("gate_only", "core_only", "joint")
                ),
                gate_only_output_match=True,
                joint_core_only_output_match=True,
                forward_count=len(shapes["reference_A"]),
                dispatch=dispatch,
            ))
        status["validation"] = dict(
            checks=checks,
            profile_forward_records=len(profiles),
            candidate_geometry_matched_reps=sum(
                row["candidate_geometry_match"] for row in checks
            ),
        )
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
print("GRAPH_JOINT_PROFILE_COMPLETE", CASE_ID, len(status["rows"]), flush=True)
