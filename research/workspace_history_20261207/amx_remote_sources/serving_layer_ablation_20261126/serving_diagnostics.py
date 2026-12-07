"""Post-campaign output divergence and A/A noise checks for the final A3B replay."""
from pathlib import Path
import collections
import csv
import json
import statistics

assert Path("/.dockerenv").exists()
D = Path("/workspace/reports/kda_system/serving_layer_ablation_20261126/a3b_e2e_v2")
status = json.loads((D / "status.json").read_text())
analysis = json.loads((D / "analysis.json").read_text())
audit = json.loads((D / "AUDIT.json").read_text())
assert status["complete"] and analysis["complete"] and audit["complete"]
triples = collections.defaultdict(dict)
for row in status["rows"]:
    triples[(row["case"], row["rep"])][row["label"]] = row
assert len(triples) == 18 and all(len(g) == 3 for g in triples.values())
rows = []
for (case, rep), group in sorted(triples.items()):
    a, b, opt = (group[k] for k in ("fixed_A", "fixed_B", "fixed_optimized"))
    by_b = {q["request"]: q for q in b["requests"]}
    by_opt = {q["request"]: q for q in opt["requests"]}
    for q in a["requests"]:
        x = q["output_ids"]
        y = by_b[q["request"]]["output_ids"]
        z = by_opt[q["request"]]["output_ids"]
        assert len(x) == len(y) == len(z) == 128
        first = next((i for i, (u, v) in enumerate(zip(x, z)) if u != v), None)
        rows.append(dict(
            case=case, rep=rep, request=q["request"],
            baseline_A_B_equal=x == y,
            baseline_final_equal=x == z,
            matching_tokens=sum(u == v for u, v in zip(x, z)),
            first_mismatch_zero_based=first,
        ))
assert len(rows) == 57
with (D / "latency_contrasts.csv").open() as f:
    contrasts = list(csv.DictReader(f))
noise = {}
for metric in ("e2e_ms", "ttft_ms", "tpot_ms", "prefill_core_ms", "prefill_layer1_ms"):
    data = {}
    for case in [x["case"] for x in analysis["results"]]:
        pairs = [x for x in contrasts if x["case"] == case and x["metric"] == metric]
        assert len(pairs) == 3
        categories = []
        for x in pairs:
            delta = float(x["optimized_minus_baseline_ms"])
            aa = float(x["AA_absolute_difference_ms"])
            categories.append("improvement_exceeds_AA" if delta < -aa else
                              "regression_exceeds_AA" if delta > aa else "within_AA")
        data[case] = categories
    noise[metric] = data
observer = {}
for metric in ("e2e_ms", "ttft_ms", "tpot_ms"):
    data = [x for x in analysis["observer_controls"] if x["metric"] == metric]
    assert len(data) == 3
    observer[metric] = dict(
        on_minus_off_ms=[x["on_minus_off_ms"] for x in data],
        on_over_off=[x["on_ms"] / x["off_ms"] for x in data],
    )
result = dict(
    complete=True,
    request_comparisons=len(rows),
    baseline_A_B_identical=sum(x["baseline_A_B_equal"] for x in rows),
    baseline_final_identical=sum(x["baseline_final_equal"] for x in rows),
    token_matches_median=statistics.median(x["matching_tokens"] for x in rows),
    token_matches_min=min(x["matching_tokens"] for x in rows),
    first_mismatch_median=statistics.median(
        x["first_mismatch_zero_based"] for x in rows if x["first_mismatch_zero_based"] is not None
    ),
    rows=rows,
    noise_screen=noise,
    observer=observer,
    interpretation="Noise screen only: per-process optimized-minus-A/A-mean is compared with the same process's absolute baseline A/B difference. It is not a confidence interval.",
)
(D / "serving_diagnostics.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({k: result[k] for k in result if k not in ("rows", "noise_screen")}, indent=2), flush=True)
print("E2E noise screen", result["noise_screen"]["e2e_ms"], flush=True)
