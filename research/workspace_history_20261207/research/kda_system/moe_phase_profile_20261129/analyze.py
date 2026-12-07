"""Summarize the six A3B prefill MoE phase traces; all stages use independent medians."""
from pathlib import Path
import json
import statistics
import sys

run = Path(sys.argv[1])
status = json.loads((run / "status.json").read_text())
rows = [json.loads(x) for x in (run / "layer_trace.jsonl").read_text().splitlines() if x.strip()]
rows = [x for x in rows if x["control"]["phase"] == "measurement" and x["mode"] == "EXTEND"]
assert status["complete"] and len(rows) == 6
assert all(x["tokens"] == 1024 and x["moe_cpu_calls"] == 1 for x in rows)
assert all("moe_internal_ms" in x for x in rows)


def stats(xs):
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs), "all": xs}


out = {
    "status": {
        "run": str(run),
        "image_digest": status["image_digest"],
        "model_revision": status["model_revision"],
        "profile_binary_sha256": status["moe_profile_binary_sha256"],
        "profile_source_sha256": status["moe_profile_source_sha256"],
        "rows": len(rows),
        "outputs_stable": status["trace"]["outputs_stable_across_repetitions"],
        "output_ids": [r["requests"][0]["output_ids"] for r in status["rows"]],
    },
    "layer_ms": stats([r["layer_ns"]["total"] / 1e6 for r in rows]),
    "moe_python_ms": stats([r["layer_ns"]["moe"] / 1e6 for r in rows]),
    "moe_components_ms": {
        k: stats([r["moe_ns"][k] / 1e6 for r in rows])
        for k in ("shared_experts", "router_projection", "routing_topk", "routed_experts")
    },
    "moe_profile_call_ms": stats([r["moe_profile_call_ms"] for r in rows]),
    "routed_internal_ms": {
        k: stats([r["moe_internal_ms"][k] for r in rows])
        for k in (
            "setup_and_init", "sort_and_align", "workspace_prepare",
            "gemm1_and_activation", "gemm2_and_route_weight", "topk_reduce",
            "dispatch_other", "operator_total", "cpp_wrapper_total"
        )
    },
}
out["routed_internal_ms"]["return_and_temp_release"] = stats([
    r["moe_internal_ms"]["cpp_wrapper_total"] - r["moe_internal_ms"]["operator_total"]
    for r in rows
])
out["routed_internal_ms"]["python_dispatch_and_phase_extract"] = stats([
    r["moe_profile_call_ms"] - r["moe_internal_ms"]["cpp_wrapper_total"]
    for r in rows
])
out["routed_internal_ms"]["module_wrapper_gap"] = stats([
    r["moe_ns"]["routed_experts"] / 1e6 - r["moe_profile_call_ms"]
    for r in rows
])
out["moe_components_ms"]["unattributed"] = stats([
    r["layer_ns"]["moe"] / 1e6 - sum(v / 1e6 for v in r["moe_ns"].values())
    for r in rows
])
(run / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2), flush=True)
