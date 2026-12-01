"""Aggregate paired seven-metric and diagnostic traces for the head graph study."""
from pathlib import Path
import json
import math
import statistics

ROOT = Path("/workspace/reports/kda_system/head_graph_ablation_20261201")
METRICS = (
    "prefill-kernel", "prefill-KDA-layer", "e2e-prefill",
    "decode-kernel", "decode-KDA-layer", "e2e-decode", "e2e-total",
)
VARIANTS = ("gpu_flow", "head_owner", "head_team")
COMPARISONS = (
    ("gpu_flow", "head_owner"),
    ("head_owner", "head_team"),
    ("gpu_flow", "head_team"),
)


def gm(values):
    return math.exp(statistics.mean(math.log(x) for x in values))


def median(values):
    return statistics.median(values)


def metrics(row, trace):
    calls = [x for x in trace if x["arm"] == row["arm"] and
             x["case"] == row["case"] and x["phase"] == row["phase"]]
    prefill = [x for x in calls if x["mode"] == "EXTEND"]
    decode = [x for x in calls if x["mode"] == "DECODE"]
    return {
        "prefill-kernel": sum(x["operator_phase_ms"]["recurrence"] for x in prefill),
        "prefill-KDA-layer": sum(x["layer_ms"] for x in prefill),
        "e2e-prefill": row["ttft_ms"],
        "decode-kernel": sum(x["operator_phase_ms"]["recurrence"] for x in decode),
        "decode-KDA-layer": sum(x["layer_ms"] for x in decode),
        "e2e-decode": row["decode_ms"],
        "e2e-total": row["total_ms"],
    }


def breakdown(row, trace, mode):
    calls = [x for x in trace if x["arm"] == row["arm"] and
             x["case"] == row["case"] and x["phase"] == "detail" and
             x["mode"] == mode]
    assert calls and all(x["detail"] for x in calls), row
    result = {
        "input_projection": sum(x["attention_ns"]["input_projection"] / 1e6 for x in calls),
        "operator_prepare": sum(x["operator_phase_ms"]["prepare"] for x in calls),
        "short_conv": sum(x["operator_phase_ms"]["short_conv"] for x in calls),
        "gate_beta": sum(x["operator_phase_ms"]["gate_beta"] for x in calls),
        "recurrence": sum(x["operator_phase_ms"]["recurrence"] for x in calls),
        "gated_norm": sum(x["operator_phase_ms"]["gated_norm"] for x in calls),
        "output_projection": sum(x["attention_ns"]["output_projection"] / 1e6 for x in calls),
        "moe": sum(x["layer_ns"]["moe"] / 1e6 for x in calls),
        "boundaries": sum(sum(x["layer_ns"][k] for k in (
            "attention_prepare", "attention_finish",
            "ffn_prepare", "ffn_finish")) / 1e6 for x in calls),
    }
    total = sum(x["layer_ms"] for x in calls)
    result["other_and_instrumentation"] = total - sum(result.values())
    result["layer_total"] = total
    result["moe_shared"] = sum(x["moe_ns"]["shared_experts"] / 1e6 for x in calls)
    result["moe_router_projection"] = sum(
        x["moe_ns"]["router_projection"] / 1e6 for x in calls)
    result["moe_routing_topk"] = sum(x["moe_ns"]["routing_topk"] / 1e6 for x in calls)
    result["moe_routed_experts"] = sum(
        x["moe_ns"]["routed_experts"] / 1e6 for x in calls)
    return result


def summarize_breakdowns(rows_by_variant):
    return {
        variant: {
            key: {
                "median_ms": median([x[key] for x in rows]),
                "median_pct": 100 * median([x[key] / x["layer_total"] for x in rows]),
                "process_range_ms": [min(x[key] for x in rows), max(x[key] for x in rows)],
            }
            for key in rows[0]
        }
        for variant, rows in rows_by_variant.items()
    }


statuses = []
for path in sorted(ROOT.glob("seed_*/status.json")):
    status = json.loads(path.read_text())
    if status.get("complete"):
        trace_path = path.parent / "layer_trace.jsonl"
        trace = [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]
        statuses.append((status, trace, path.parent))
assert len(statuses) == 3, [(x[0]["seed"], x[2]) for x in statuses]
assert sorted(x[0]["seed"] for x in statuses) == [0, 1, 2]
assert len({x[0]["image_digest"] for x in statuses}) == 1
assert len({x[0]["model_revision"] for x in statuses}) == 1
assert len({x[0]["graph_receipt"]["binary_sha256"] for x in statuses}) == 1

result = {
    "model": "Kimi-Linear-48B-A3B-Instruct",
    "selected_layer": 1,
    "batch": 1,
    "output_tokens": 32,
    "seed_dirs": [str(path) for _, _, path in statuses],
    "image_digest": statuses[0][0]["image_digest"],
    "model_revision": statuses[0][0]["model_revision"],
    "graph_receipt": statuses[0][0]["graph_receipt"],
    "metrics": {},
    "detail": {},
    "detail_decode": {},
    "output_parity": all(all(s["output_parity"].values()) for s, _, _ in statuses),
}
for length in (4096, 8192):
    case = f"L{length}"
    per_seed = []
    detail = {v: [] for v in VARIANTS}
    detail_decode = {v: [] for v in VARIANTS}
    for status, trace, _ in statuses:
        arms = {}
        for variant in VARIANTS:
            rows = [row for row in status["rows"] if row["case"] == case and
                    row["variant"] == variant]
            assert len(rows) == 2, (status["seed"], case, variant)
            values = [metrics(row, trace) for row in rows]
            arm_mean = {key: statistics.mean(v[key] for v in values) for key in METRICS}
            arm_aa = {key: abs(values[0][key] - values[1][key]) / arm_mean[key]
                      for key in METRICS}
            arms[variant] = {"means": arm_mean, "aa": arm_aa, "raw": values}
            detail_row = next(row for row in status["detail_rows"] if
                              row["case"] == case and row["variant"] == variant)
            detail[variant].append(breakdown(detail_row, trace, "EXTEND"))
            detail_decode[variant].append(breakdown(detail_row, trace, "DECODE"))
        per_seed.append({"seed": status["seed"], "arms": arms})
    summary = {"arms": {}, "comparisons": {}, "per_seed": per_seed}
    for variant in VARIANTS:
        summary["arms"][variant] = {
            key: {
                "median_ms": median([x["arms"][variant]["means"][key] for x in per_seed]),
                "aa_max_pct": 100 * max(x["arms"][variant]["aa"][key] for x in per_seed),
                "aa_median_pct": 100 * median([x["arms"][variant]["aa"][key] for x in per_seed]),
            } for key in METRICS
        }
    for source, target in COMPARISONS:
        comparison = {}
        for key in METRICS:
            ratios = [x["arms"][source]["means"][key] /
                      x["arms"][target]["means"][key] for x in per_seed]
            comparison[key] = {
                "geomean_speedup": gm(ratios),
                "process_range": [min(ratios), max(ratios)],
                "ratios": ratios,
            }
        summary["comparisons"][source + "_to_" + target] = comparison
    result["metrics"][case] = summary
    result["detail"][case] = summarize_breakdowns(detail)
    result["detail_decode"][case] = summarize_breakdowns(detail_decode)

out = ROOT / "summary.json"
out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print("HEAD_ABLATION_AGGREGATE_COMPLETE", out, flush=True)
for case in ("L4096", "L8192"):
    print(case)
    summary = result["metrics"][case]
    for key in METRICS:
        arms = [summary["arms"][v][key]["median_ms"] for v in VARIANTS]
        gains = [summary["comparisons"][a + "_to_" + b][key]["geomean_speedup"]
                 for a, b in COMPARISONS]
        aa = max(summary["arms"][v][key]["aa_max_pct"] for v in VARIANTS)
        print(key, "ms", *(round(x, 3) for x in arms),
              "speedups", *(round(x, 3) for x in gains),
              "AAmax%", round(aa, 2))
