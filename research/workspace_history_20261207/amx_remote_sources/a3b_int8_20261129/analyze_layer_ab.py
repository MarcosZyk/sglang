"""Summarize the selected-layer A1/B/A2 prefill experiment."""
import argparse
import json
from pathlib import Path
from statistics import median

assert Path("/.dockerenv").exists()
parser = argparse.ArgumentParser()
parser.add_argument("--run-dir", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
run_dir = Path(args.run_dir)
status = json.loads((run_dir / "status.json").read_text())
assert status["complete"] and status["trace"]["a1_a2_output_equal"]
traces = [json.loads(s) for s in (run_dir / "layer_trace.jsonl").read_text().splitlines() if s.strip()]
traces = [x for x in traces if x["control"]["phase"] == "measurement"]
variants = ("A1", "B", "A2")
reps = status["repetitions"]
assert len(traces) == reps * len(variants)
rows = []
for row in traces:
    def ms(ns):
        return ns / 1e6
    rows.append({
        "rep": row["control"]["rep"],
        "variant": row["control"]["variant"],
        "prefill_kernel_ms": ms(row["attention_ns"]["operator_wall"]),
        "prefill_kda_layer_ms": ms(row["layer_ns"]["total"]),
        "moe_total_ms": ms(row["layer_ns"]["moe"]),
        "moe_routed_ms": ms(row["moe_ns"]["routed_experts"]),
        "moe_shared_ms": ms(row["moe_ns"]["shared_experts"]),
        "router_ms": ms(row["moe_ns"]["router_projection"] + row["moe_ns"]["routing_topk"]),
        "input_projection_ms": ms(row["attention_ns"]["input_projection"]),
        "output_projection_ms": ms(row["attention_ns"]["output_projection"]),
    })
metrics = [key for key in rows[0] if key.endswith("_ms")]
by_rep = {rep: {x["variant"]: x for x in rows if x["rep"] == rep} for rep in range(reps)}
assert all(set(x) == set(variants) for x in by_rep.values())
summary = {}
for metric in metrics:
    variants_median = {variant: median(x[metric] for x in rows if x["variant"] == variant)
                       for variant in variants}
    pairs = []
    for rep, cohort in by_rep.items():
        baseline = (cohort["A1"][metric] + cohort["A2"][metric]) / 2
        b = cohort["B"][metric]
        pairs.append({
            "rep": rep, "a1_ms": cohort["A1"][metric], "b_ms": b,
            "a2_ms": cohort["A2"][metric],
            "a_avg_ms": baseline, "gain_ms": baseline - b,
            "speedup": baseline / b,
            "aa_drift_ms": cohort["A2"][metric] - cohort["A1"][metric],
        })
    summary[metric] = {
        "variant_medians_ms": variants_median,
        "median_gain_ms": median(x["gain_ms"] for x in pairs),
        "median_speedup": median(x["speedup"] for x in pairs),
        "median_aa_drift_ms": median(x["aa_drift_ms"] for x in pairs),
        "pairs": pairs,
    }
out = {
    "run_dir": str(run_dir),
    "scope": "Only A3B KDA layer 1 routed MoE switches to W8A8 in B; all other weights and paths unchanged.",
    "case_id": "M_B1",
    "tokens": status["input_token_limit"],
    "cores": 64,
    "reps": reps,
    "model_revision": status["model_revision"],
    "image_digest": status["image_digest"],
    "output_check": status["trace"],
    "metrics": summary,
}
Path(args.output).parent.mkdir(parents=True, exist_ok=True)
Path(args.output).write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps({key: {k: value[k] for k in ("median_gain_ms", "median_speedup", "median_aa_drift_ms")}
                  for key, value in summary.items() if key in ("prefill_kernel_ms", "prefill_kda_layer_ms", "moe_total_ms", "moe_routed_ms")}))
