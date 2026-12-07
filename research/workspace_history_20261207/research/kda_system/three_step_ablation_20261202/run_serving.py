"""Paired A3B 4K/8K serving study: GPU-flow, head owner, head team."""
from pathlib import Path
import argparse
import datetime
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
HERE = Path(__file__).resolve().parent
CAMPAIGN = ROOT / "reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4"
PLAN = json.loads((CAMPAIGN / "plan.json").read_text())
PAYLOAD = json.loads((CAMPAIGN / "payload.json").read_text())
CASE = next(x for x in PLAN["cases"] if x["case_id"] == "L_B1")
SOURCE_IDS = PAYLOAD[CASE["requests"][0]]["input_ids"]
assert len(SOURCE_IDS) == 6843
IDS_8K = (SOURCE_IDS + SOURCE_IDS[1:] * 2)[:8192]
assert len(IDS_8K) == 8192

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--variant", choices=("G","S1","S2","S3","paired"), default="paired")
parser.add_argument("--rounds", type=int, default=4)
parser.add_argument("--requests", type=int, default=6)
parser.add_argument("--warmups", type=int, default=3)
args = parser.parse_args()
GRAPH_NAME = "kda_three_step_20261202"

assert args.seed in (0, 1, 2)
DEST = (ROOT / "reports/kda_system/three_step_ablation_20261202/serving" /
        ("single_arm_8k_" + args.variant + "_" + str(args.seed) + "_" +
         datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")))
DEST.mkdir(parents=True, exist_ok=False)
STATUS = DEST / "status.json"
LOG = DEST / "server.log"
TRACE = DEST / "layer_trace.jsonl"
CONTROL = DEST / "study_control.json"
AB_CONTROL = DEST / "ab_control.json"
COOP_CONTROL = DEST / "coop_control.json"
COOP_TRACE = DEST / "coop_trace.jsonl"
BASE = "http://127.0.0.1:30000"
VARIANTS = ("G","S1","S2","S3")
OUTPUT_TOKENS = 32
server = None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=5) as response:
        return json.load(response)


def set_variant(variant, case, phase, arm, detail):
    assert variant in VARIANTS
    write_json(AB_CONTROL, {"variant": "baseline" if variant == "gpu_flow" else "amx"})
    write_json(COOP_CONTROL, {"variant": "coop" if variant in VARIANTS else "amx",
                              "case": case, "phase": phase})
    write_json(CONTROL, {"variant": variant, "case": case, "phase": phase,
                         "arm": arm, "detail": detail})


def generate(length, variant, phase, arm, detail, output_tokens=OUTPUT_TOKENS):
    case = f"L{length}"
    set_variant(variant, case, phase, arm, detail)
    ids = SOURCE_IDS[:4096] if length == 4096 else IDS_8K
    rid = f"head_ab_{args.seed}_{case}_{phase}_{arm}_{variant}"
    body = {
        "rid": [rid],
        "input_ids": [ids],
        "sampling_params": {
            "max_new_tokens": output_tokens,
            "temperature": 0,
            "ignore_eos": True,
        },
        "stream": True,
    }
    request = urllib.request.Request(
        BASE + "/generate",
        data=json.dumps(body, separators=(",", ":")).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter_ns()
    first = None
    events = []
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
            events.append(event)
            if first is None and event.get("output_ids"):
                first = time.perf_counter_ns()
    finished = time.perf_counter_ns()
    assert events and first is not None
    final = events[-1]
    info = final["meta_info"]
    assert info["id"] == rid and info["prompt_tokens"] == length, info
    assert info["completion_tokens"] == output_tokens and info.get("cached_tokens", 0) == 0, info
    assert len(final["output_ids"]) == output_tokens
    return {
        "case": case, "phase": phase, "arm": arm, "variant": variant,
        "detail": detail, "input_tokens": length,
        "completion_tokens": output_tokens,
        "output_ids": final["output_ids"], "text": final.get("text"),
        "ttft_ms": (first - started) / 1e6,
        "decode_ms": (finished - first) / 1e6,
        "total_ms": (finished - started) / 1e6,
        "stream_events": len(events),
    }


def coverage(row, trace):
    calls = [x for x in trace if x["case"] == row["case"] and
             x["phase"] == row["phase"] and x["arm"] == row["arm"]]
    prefill = [x for x in calls if x["mode"] == "EXTEND"]
    decode = [x for x in calls if x["mode"] == "DECODE"]
    assert len(prefill) == row["input_tokens"] // 4096, (row, prefill)
    assert len(decode) == row["completion_tokens"] - 1, (row, len(decode))
    assert sum(x["tokens"] for x in prefill) == row["input_tokens"]
    assert all(x["tokens"] == 1 for x in decode)
    assert all(x["variant"] == row["variant"] and x["operator_calls"] == 1 for x in calls)
    return {"prefill_calls": len(prefill), "decode_calls": len(decode),
            "prefill_tokens": [x["tokens"] for x in prefill],
            "core_variants": sorted({x["variant"] for x in calls})}


graph_receipt = json.loads(
    (ROOT / ".cache/torch_extensions" / GRAPH_NAME / "receipt.json").read_text()
)
assert graph_receipt["source_sha256"] == sha(
    ROOT / "research/kda_system/gpu_graph_ab_v2_20261201/kda_graph_ab_v2.cpp"
)
status = {
    "complete": False, "measurement_kind": "observer" if os.environ.get("AMX_HEAD_DIAG_OBSERVER")=="1" else "phase_wall",
    "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "seed": args.seed,
    "fixed_variant": args.variant,
    "input_length": 8192,
    "model_revision": PLAN["model_revision"],
    "image_digest": "sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503",
    "graph_receipt": graph_receipt,
    "source_sha256": {str(path.relative_to(ROOT)): sha(path) for path in (
        HERE / "run_serving.py", HERE / "runtime_study.py",
        HERE / "plugin/sitecustomize.py", HERE / "build.py", HERE / "validate_replay.py",
        ROOT / "research/kda_system/cooperative_head_20261130/cooperative_head.inc",
        ROOT / "research/kda_system/gpu_graph_ab_v2_20261201/kda_graph_ab_v2.cpp",
    )},
    "fixed_decode": "kda_cache_vecnorm::reference C32 mode2 tune447",
    "warmups": [], "rows": [], "detail_rows": [], "coverage": {},
}
write_json(STATUS, status)
TRACE.write_text("")
COOP_TRACE.write_text("")
set_variant("S1" if args.variant=="paired" else args.variant, "startup", "startup", "startup", False)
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
    write_json(STATUS, status)
    env = {
        **os.environ,
        "LD_PRELOAD": "",
        "PYTHONPATH": str(HERE / "plugin"),
        "AMX_HEAD_ABLATION": "1",
        "AMX_HEAD_ABLATION_CONTROL": str(CONTROL),
        "AMX_HEAD_ABLATION_TRACE": str(TRACE),
        "AMX_KDA_COOP_E2E": "1",
        "AMX_KDA_AB_CONTROL": str(AB_CONTROL),
        "AMX_KDA_COOP_CONTROL": str(COOP_CONTROL),
        "AMX_KDA_COOP_TRACE": str(COOP_TRACE),
        "AMX_MOE_DEFAULT_VARIANT": "candidate",
        "AMX_MOE_WORKSPACE_MAX_TOKENS": "4096",
        "AMX_COOP_MAX_PREFILL_TOKENS": "8192",
        "AMX_POOL_MAX_BYTES": str(2 << 30),
        "SGLANG_CPU_OMP_THREADS_BIND": ",".join(map(str, cpus)),
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "false",
        "SGLANG_DIAG_BYPASS_HEALTH_GENERATE": "1",
    }
    for key in ("OMP_PLACES", "OMP_PROC_BIND", "OMP_WAIT_POLICY",
                "AMX_DIAG_CONTROL", "AMX_UNIFIED_TRACE",
                "MALLOC_MMAP_THRESHOLD_", "MALLOC_TRIM_THRESHOLD_",
                "AMX_MOE_VARIANT_CONTROL", "AMX_POOL_SERVING",
                "AMX_MOE_WORKSPACE_SERVING", "AMX_FUSED_GATE_E2E"):
        env.pop(key, None)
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
            detail = get("/server_info")
            assert info["model_type"] == "kimi_linear"
            assert detail["device"] == "cpu" and detail["disable_radix_cache"]
            break
        except Exception:
            if time.monotonic() > deadline:
                raise RuntimeError("Server readiness timeout")
            time.sleep(5)
    status["ready_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    write_json(STATUS, status)
    time.sleep(10)

    import random
    rng=random.Random(args.seed+12202)
    warm_variants=VARIANTS if args.variant=="paired" else (args.variant,)
    for variant in warm_variants:
        for rep in range(args.warmups):
            arm=f"warm_{variant}_{rep}"
            row=generate(8192,variant,"warmup",arm,False)
            status["warmups"].append(row)
            write_json(STATUS,status)
    status["pairs"]=[]
    pairs=(("G","S1"),("S1","S2"),("S2","S3"),("G","S3"))
    if args.variant=="paired":
        for rep in range(args.rounds):
            order=list(pairs);rng.shuffle(order)
            for base,candidate in order:
                arms=[]
                for role,variant in (("base0",base),("candidate",candidate),("base1",base)):
                    arm=f"r{rep}_{base}_to_{candidate}_{role}"
                    status["active"]={"case":"L8192","phase":"main","arm":arm,"variant":variant}
                    write_json(STATUS,status)
                    row=generate(8192,variant,"main",arm,False)
                    status["rows"].append(row);arms.append(arm)
                    write_json(STATUS,status)
                    print("PAIRED_MAIN",args.seed,rep,base,candidate,role,round(row["ttft_ms"],3),flush=True)
                status["pairs"].append({"round":rep,"baseline":base,"candidate":candidate,"arms":arms})
                write_json(STATUS,status)
    else:
        for rep in range(args.requests):
            arm=f"main_8192_{rep}"
            row=generate(8192,args.variant,"main",arm,False)
            status["rows"].append(row)
            write_json(STATUS,status)
            print("SINGLE_MAIN",args.variant,args.seed,rep,round(row["ttft_ms"],3),flush=True)

    trace = [json.loads(line) for line in TRACE.read_text().splitlines() if line.strip()]
    for row in status["rows"]:
        status["coverage"][row["arm"]] = coverage(row, trace)
        calls = [x for x in trace if x["case"] == row["case"] and
                 x["phase"] == row["phase"] and x["arm"] == row["arm"]]
        prefill = [x for x in calls if x["mode"] == "EXTEND"]
        decode = [x for x in calls if x["mode"] == "DECODE"]
        assert len(prefill) == 2 and len(decode) == 31
        row["auxiliary_ms"] = {
            "prefill_gate_plus_core_ms": sum(x["operator_phase_ms"]["gate_beta"]+x["operator_phase_ms"]["recurrence"] for x in prefill),
            "prefill_graph_wall_ms": sum(x["operator_wall_ms"] for x in prefill),
        }
        row["metrics"] = {
            "prefill_kernel_ms": sum(x["operator_phase_ms"]["recurrence"] for x in prefill),
            "prefill_layer_ms": sum(x["layer_ms"] for x in prefill),
            "e2e_prefill_ms": row["ttft_ms"],
            "decode_kernel_ms": sum(x["operator_phase_ms"]["recurrence"] for x in decode),
            "decode_layer_ms": sum(x["layer_ms"] for x in decode),
            "e2e_decode_ms": row["decode_ms"],
            "e2e_total_ms": row["total_ms"],
        }
    outputs = [row["output_ids"] for row in status["rows"]]
    status["output_parity"] = all(ids == outputs[0] for ids in outputs)
    status["output_parity_by_variant"] = {
        v: all(r["output_ids"] == next(x["output_ids"] for x in status["rows"] if x["variant"]==v)
               for r in status["rows"] if r["variant"]==v) for v in VARIANTS}
    amx_outputs = [r["output_ids"] for r in status["rows"] if r["variant"]!="G"]
    status["amx_output_parity"] = all(x==amx_outputs[0] for x in amx_outputs)
    assert status["amx_output_parity"] and all(status["output_parity_by_variant"].values())
    status["trace_rows"] = len(trace)
    status["complete"] = True
    status["active"] = None
    status["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    write_json(STATUS, status)
    print("SINGLE_ARM_COMPLETE", args.variant, args.seed, DEST, flush=True)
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
