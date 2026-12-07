"""A3B end-to-end text generation with original AMX vs cooperative prefill."""
from pathlib import Path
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
PLUGIN = HERE / "plugin"
CAMPAIGN = ROOT / "reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4"
PLAN = json.loads((CAMPAIGN / "plan.json").read_text())
PAYLOAD = json.loads((CAMPAIGN / "payload.json").read_text())
CASE = next(x for x in PLAN["cases"] if x["case_id"] == "L_B1")
SOURCE_IDS = PAYLOAD[CASE["requests"][0]]["input_ids"]
assert len(SOURCE_IDS) == 6843
BLOCK = "材料记录：这段文字只用于测试长上下文推理。服务器会先处理输入，再逐个生成输出；记录中的地点、日期和人物均无特殊含义。"
LONG_BODY = BLOCK * 200
CHATS = (
    ("short_grounding", "桌上有一个红色杯子。杯子是什么颜色？请只回答颜色。", 64),
    ("short_explanation", "请用两三句话解释快速排序，并写出它的平均时间复杂度。", 160),
    ("long_recall", "请阅读材料。\n" + LONG_BODY +
     "\n最后一条记录：实验代号是蓝色彗星-731。问题：实验代号是什么？请只回答代号。", 160),
    ("long_summary", "请阅读材料。\n" + LONG_BODY +
     "\n最后一条记录：实验代号是蓝色彗星-731。请用两句自然中文概括服务器的执行流程，并给出实验代号。", 192),
)
GENERATE = (("short_ids_128", SOURCE_IDS[:128], 32),
            ("long_ids_6843", SOURCE_IDS, 64))
DEST = (ROOT / "reports/kda_system/cooperative_head_20261130/e2e" /
        ("generation_" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")))
DEST.mkdir(parents=True, exist_ok=False)
BASE = "http://127.0.0.1:30000"
AB_CONTROL = DEST / "base_control.json"
CONTROL = DEST / "control.json"
TRACE = DEST / "core_route.jsonl"
STATUS = DEST / "status.json"
LOG = DEST / "server.log"
server = None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=5) as response:
        return json.load(response)


def request(path, body):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(body, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json"})
    started = time.perf_counter_ns()
    events = []
    with urllib.request.urlopen(req, timeout=900) as response:
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            item = raw[5:].strip()
            if item == b"[DONE]":
                break
            parsed = json.loads(item)
            if "error" in parsed:
                raise RuntimeError(str(parsed["error"]))
            events.append(parsed)
    assert events
    return events, (time.perf_counter_ns() - started) / 1e6


def chat(name, prompt, limit, mode):
    events, elapsed = request("/v1/chat/completions", {
        "model": "kimi-linear-48b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": limit, "stream": True,
    })
    content, reasoning = [], []
    finish = None
    for event in events:
        for choice in event.get("choices", []):
            delta = choice.get("delta", {})
            content.append(delta.get("content") or "")
            reasoning.append(delta.get("reasoning_content") or "")
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    row = {
        "kind": "chat", "case": name, "variant": mode, "prompt_chars": len(prompt),
        "max_tokens": limit, "content": "".join(content),
        "reasoning": "".join(reasoning), "finish_reason": finish,
        "stream_events": len(events), "elapsed_ms": elapsed,
    }
    assert row["content"] or row["reasoning"], row
    assert finish in ("stop", "length"), row
    return row


def generate(name, ids, limit, mode, phase="measurement"):
    rid = f"coop_e2e_{phase}_{mode}_{name}"
    events, elapsed = request("/generate", {
        "rid": [rid], "input_ids": [ids],
        "sampling_params": {"max_new_tokens": limit, "temperature": 0, "ignore_eos": True},
        "stream": True,
    })
    final = events[-1]
    info = final["meta_info"]
    assert info["id"] == rid and info["prompt_tokens"] == len(ids), (name, info)
    assert info["completion_tokens"] == limit and info.get("cached_tokens", 0) == 0, (name, info)
    assert len(final["output_ids"]) == limit
    return {
        "kind": "generate", "case": name, "variant": mode, "phase": phase,
        "input_tokens": len(ids), "output_ids": final["output_ids"],
        "text": final.get("text"), "completion_tokens": info["completion_tokens"],
        "stream_events": len(events), "elapsed_ms": elapsed,
    }


status = {
    "complete": False,
    "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "model_revision": PLAN["model_revision"],
    "image_digest": "sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503",
    "cases": [x[0] for x in CHATS] + [x[0] for x in GENERATE],
    "rows": [], "warmups": [],
    "binary_receipt": json.loads(
        (ROOT / ".cache/torch_extensions/kda_graph_coop_e2e_20261201/receipt.json").read_text()),
    "team_only_receipt": json.loads(
        (ROOT / ".cache/torch_extensions/kda_cache_team_only_e2e_20261201/receipt.json").read_text()),
    "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in (
        HERE / "build_graph.py", HERE / "runtime_coop.py",
        HERE / "plugin/sitecustomize.py", Path(__file__),
        ROOT / "research/kda_system/cooperative_head_20261130/cooperative_head.inc",
        ROOT / "research/kda_system/gpu_graph_ab_v2_20261201/kda_graph_ab_v2.cpp",
    )},
}
write_json(STATUS, status)
write_json(AB_CONTROL, {"variant": "amx"})
write_json(CONTROL, {"variant": "amx", "case": "startup", "phase": "startup"})
TRACE.write_text("")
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
    env = {
        **os.environ, "LD_PRELOAD": "", "PYTHONPATH": str(PLUGIN),
        "AMX_KDA_COOP_E2E": "1", "AMX_KDA_AB_CONTROL": str(AB_CONTROL),
        "AMX_KDA_COOP_CONTROL": str(CONTROL), "AMX_KDA_COOP_TRACE": str(TRACE),
        "AMX_MOE_DEFAULT_VARIANT": "candidate", "AMX_MOE_WORKSPACE_MAX_TOKENS": "4096",
        "AMX_COOP_MAX_PREFILL_TOKENS": "8192", "AMX_POOL_MAX_BYTES": str(2 << 30),
        "SGLANG_CPU_OMP_THREADS_BIND": ",".join(map(str, cpus)),
        "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
        "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "false",
        "SGLANG_DIAG_BYPASS_HEALTH_GENERATE": "1",
    }
    for key in ("OMP_PLACES", "OMP_PROC_BIND", "OMP_WAIT_POLICY",
                "AMX_DIAG_CONTROL", "AMX_UNIFIED_TRACE",
                "MALLOC_MMAP_THRESHOLD_", "MALLOC_TRIM_THRESHOLD_",
                "AMX_MOE_VARIANT_CONTROL", "AMX_POOL_SERVING",
                "AMX_MOE_WORKSPACE_SERVING"):
        env.pop(key, None)
    command = [sys.executable] + PLAN["original_command"][1:]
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
            break
        except Exception:
            if time.monotonic() > deadline:
                raise RuntimeError("Server readiness timeout")
            time.sleep(5)
    status["ready_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    write_json(STATUS, status)
    time.sleep(10)
    for mode in ("amx", "coop"):
        write_json(CONTROL, {"variant": mode, "case": "warmup", "phase": "warmup"})
        row = generate("warmup_ids_32", SOURCE_IDS[:32], 8, mode, "warmup")
        status["warmups"].append(row)
        write_json(STATUS, status)
    for name, prompt, limit in CHATS:
        for mode in ("amx", "coop"):
            status["active"] = {"case": name, "variant": mode}
            write_json(CONTROL, {"variant": mode, "case": name, "phase": "measurement"})
            write_json(STATUS, status)
            row = chat(name, prompt, limit, mode)
            status["rows"].append(row)
            write_json(STATUS, status)
            print("COOP_E2E_CHAT", mode, name, repr(row["content"][:120]),
                  repr(row["reasoning"][:80]), row["finish_reason"], flush=True)
    for name, ids, limit in GENERATE:
        for mode in ("amx", "coop"):
            status["active"] = {"case": name, "variant": mode}
            write_json(CONTROL, {"variant": mode, "case": name, "phase": "measurement"})
            write_json(STATUS, status)
            row = generate(name, ids, limit, mode)
            status["rows"].append(row)
            write_json(STATUS, status)
            print("COOP_E2E_IDS", mode, name, row["output_ids"][:8],
                  repr((row["text"] or "")[:100]), flush=True)
    pairs = {}
    for row in status["rows"]:
        pairs.setdefault(row["case"], {})[row["variant"]] = row
    assert len(pairs) == len(CHATS) + len(GENERATE)
    checks = {}
    for name, pair in pairs.items():
        assert set(pair) == {"amx", "coop"}
        if pair["amx"]["kind"] == "chat":
            equal = all(pair["amx"][field] == pair["coop"][field]
                        for field in ("content", "reasoning", "finish_reason"))
        else:
            equal = pair["amx"]["output_ids"] == pair["coop"]["output_ids"]
        checks[name] = equal
    status["parity"] = checks
    trace = [json.loads(line) for line in TRACE.read_text().splitlines() if line.strip()]
    coverage = {}
    for name in status["cases"]:
        rows = [x for x in trace if x["case"] == name and x["phase"] == "measurement"]
        coverage[name] = {
            "amx_prefill_operator_calls": sum(x["variant"] == "amx" for x in rows),
            "coop_prefill_operator_calls": sum(x["variant"] == "coop" for x in rows),
            "coop_team_eligible_calls": sum(x["team_eligible"] for x in rows),
            "coop_chunk_lengths": sorted(set(x["tokens"] for x in rows if x["variant"] == "coop")),
        }
        assert coverage[name]["amx_prefill_operator_calls"] > 0, (name, coverage[name])
        assert coverage[name]["coop_prefill_operator_calls"] > 0, (name, coverage[name])
    for name in ("long_recall", "long_summary", "short_ids_128", "long_ids_6843"):
        assert coverage[name]["coop_team_eligible_calls"] > 0, (name, coverage[name])
    status["route_coverage"] = coverage
    assert all(checks.values()), checks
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
print("COOP_E2E_GENERATION_COMPLETE", DEST, flush=True)
