"""Paired A/B/A 8K A3B serving profile for GPU-flow and AMX KDA graphs."""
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
DEST = ROOT / "reports/kda_system/gpu_graph_ab_v2_20261201" / ("a3b_8k_32tok_smoke_" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
DEST.mkdir(parents=True, exist_ok=False)
BASE_URL = "http://127.0.0.1:30000"
CONTROL = DEST / "control.json"
TRACE = DEST / "layer_trace.jsonl"
STATUS = DEST / "status.json"
LOG = DEST / "server.log"
CASES = ("L_B1",)
REPS = 1
OUTPUT_TOKENS = 32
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


def input_ids_8k(ids):
    assert len(ids) == 6843
    # Preserve the single leading BOS and extend the recorded text-token stream.
    continuation = ids[1:]
    return (ids + (continuation * 2))[:8192]


def generate(case_id, phase, rep, arm, variant, output_tokens):
    case = next(x for x in PLAN["cases"] if x["case_id"] == case_id)
    names = case["requests"]
    write_json(CONTROL, dict(case_id=case_id, phase=phase, rep=rep, arm=arm, variant=variant))
    body = dict(
        rid=[f"graph_ab_{phase}_{case_id}_r{rep}_a{arm}_{variant}_{name}" for name in names],
        input_ids=[input_ids_8k(PAYLOAD[name]["input_ids"]) for name in names],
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
    first_token_ns = None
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
            if first_token_ns is None and item.get("output_ids"):
                first_token_ns = time.perf_counter_ns()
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
            request=name, output_ids=ids, text=item.get("text"),
            output_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        ))
    assert first_token_ns is not None
    return dict(
        case_id=case_id, phase=phase, rep=rep, arm=arm, variant=variant,
        output_tokens=output_tokens,
        ttft_ms=(first_token_ns-start)/1e6,
        elapsed_ms=(time.perf_counter_ns() - start) / 1e6,
        requests=outputs,
    )


status = dict(
    complete=False,
    started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    layer_id=1, core="gpu_graph_ab_v2", shadow=False,
    cases=list(CASES), repetitions=REPS, input_tokens=8192,
    output_tokens=OUTPUT_TOKENS, arm_warmups_per_measurement=1,
    warmups=[], rows=[], trace=None,
    source_sha256={
        str(path.relative_to(ROOT)): sha(path) for path in (
            SOURCE/"kda_graph_ab_v2.cpp",
            ROOT/"research/kda_system/gpu_graph_cpu_baseline_v7_20261201/kda_gpu_port_v7.cpp",
            ROOT/"research/kda_system/cache_tuning_20261111/kda_cache.cpp",
            ROOT/"research/kda_system/cache_tuning_20261111/cache_helpers.inc",
            ROOT/"research/kda_system/avx_norm_v1_20261201/build_vecnorm.py",
            ROOT/".cache/torch_extensions/kda_cache_vecnorm_20261201/kda_cache_vecnorm.cpp",
            ROOT/"research/kda_system/gate_prealloc_20261128/direct_short_conv_fused_v2.cpp",
            SOURCE/"runtime_ab.py",
            PLUGIN/"profile_runtime.py", PLUGIN/"sitecustomize.py",
            ROOT/"research/kda_system/moe_workspace_20261129/runtime.py",
            ROOT/"research/kda_system/allocator_reuse_20261129/pool_plugin/pool_runtime.py",
            ROOT/"research/kda_system/allocator_reuse_20261129/plan.json",
            Path(__file__),
        )
    },
    binary_receipt=json.loads(
        (ROOT/".cache/torch_extensions/kda_graph_ab_v2_20261201/receipt.json").read_text()
    ),
    conv_binary_receipt=json.loads(
        (ROOT/".cache/torch_extensions/kda_short_conv_fused_v2_20261128/receipt.json").read_text()
    ),
    moe_binary_sha256=sha(ROOT/".cache/moe_workspace_20261129/build/sgl_moe_workspace_20261129.so"),
    pool_binary_sha256=sha(ROOT/".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so"),
    model_revision=PLAN["model_revision"],
    image_digest="sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503",
)
write_json(STATUS, status)
write_json(CONTROL, dict(case_id="startup", phase="startup", rep=-1, arm=-1, variant="baseline"))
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
            "AMX_KDA_AB_CONTROL": str(CONTROL),
            "AMX_MOE_DEFAULT_VARIANT": "candidate",
            "AMX_MOE_WORKSPACE_MAX_TOKENS": "4096",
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
        for warmup in range(1):
            for variant in ("baseline", "amx"):
                for case_id in CASES:
                    arm = 0 if variant == "baseline" else 1
                    status["active"] = dict(phase="warmup", case_id=case_id,
                                            rep=warmup, arm=arm, variant=variant)
                    write_json(STATUS, status)
                    row = generate(case_id, "warmup", warmup, arm, variant, OUTPUT_TOKENS)
                    status["warmups"].append(row)
                    write_json(STATUS, status)

        for rep in range(REPS):
            for arm, variant in enumerate(("baseline", "amx", "baseline")):
                for case_id in CASES:
                    status["active"] = dict(phase="arm_warmup", case_id=case_id,
                                            rep=rep, arm=arm, variant=variant)
                    write_json(STATUS, status)
                    warm = generate(case_id, "arm_warmup", rep, arm, variant,
                                    OUTPUT_TOKENS)
                    status["warmups"].append(warm)
                    write_json(STATUS, status)
                    status["active"] = dict(phase="measurement", case_id=case_id,
                                            rep=rep, arm=arm, variant=variant)
                    write_json(STATUS, status)
                    row = generate(case_id, "measurement", rep, arm, variant,
                                   OUTPUT_TOKENS)
                    status["rows"].append(row)
                    write_json(STATUS, status)
                    print("KDA_GRAPH_AB_8K", rep, arm, variant,
                          round(row["elapsed_ms"], 1), flush=True)

        traces = [json.loads(x) for x in TRACE.read_text().splitlines() if x.strip()]
        measured = [x for x in traces if x["control"]["phase"] == "measurement"]
        assert len(measured) == 2 * 3 * REPS
        for row in measured:
            assert row["layer_id"] == 1 and row["operator_calls"] == 1, row
            assert row["moe_cpu_calls"] == 1, row
            assert row["selected_moe_candidate_calls"] == 1, row
            assert row["pool_before"] is not None and row["pool_after"] is not None, row
            assert row["pool_after"]["misses"] == row["pool_before"]["misses"], row
            assert row["moe_backend"]["experts_quant_method"] == "UnquantizedFusedMoEMethod", row
            assert all(row["moe_backend"][name] for name in
                       ("experts_amx", "shared_gate_up_amx", "shared_down_amx", "router_amx")), row
            assert row["layer_ns"]["total"] > 0 and row["attention_ns"]["operator_wall"] > 0
            assert all(row["operator_phase_ms"][name] > 0 for name in
                       ("short_conv", "gate_beta", "recurrence", "gated_norm"))
            assert row["variant"] == row["control"]["variant"]
        counts = {}
        for rep in range(REPS):
            for arm, variant in enumerate(("baseline", "amx", "baseline")):
                cohort = [x for x in measured if x["control"]["rep"] == rep
                          and x["control"]["arm"] == arm]
                assert len(cohort) == 2 and all(x["variant"] == variant for x in cohort)
                assert [x["tokens"] for x in cohort] == [4096, 4096], cohort
                assert [x["extend_prefix_lens_cpu"] for x in cohort] == [[0], [4096]], cohort
                counts[f"r{rep}_a{arm}_{variant}"] = 2
        outputs = [r["requests"][0]["output_ids"] for r in status["rows"]]
        status["cross_variant_output_ids_equal"] = all(x == outputs[0] for x in outputs)
        assert status["cross_variant_output_ids_equal"], outputs
        status["trace"] = dict(
            records=len(traces), measured_records=len(measured),
            counts=counts, all_selected_operator_calls_once=True,
            outputs_stable_across_repetitions=status["cross_variant_output_ids_equal"],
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
print("KDA_GRAPH_AB_8K_COMPLETE", len(status["rows"]), flush=True)
