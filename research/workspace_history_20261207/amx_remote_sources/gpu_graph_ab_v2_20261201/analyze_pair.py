"""Summarize same-process A/B/A 8K serving observations."""
from pathlib import Path
import json
import math
import statistics
import sys

profile = Path(sys.argv[1])
status = json.loads((profile / "status.json").read_text())
assert status["complete"], status.get("error")
trace = [json.loads(x) for x in (profile / "layer_trace.jsonl").read_text().splitlines()
         if x.strip()]
measured = [x for x in trace if x["control"]["phase"] == "measurement"]
reps = status["repetitions"]
assert len(status["rows"]) == 3 * reps and len(measured) == 6 * reps

# The two 4K model forwards constitute one 8K request.
def two_call(trace_pair, key):
    root, leaf = key.split(".", 1)
    field = {
        "layer": ("layer_ns", 1e6),
        "attention": ("attention_ns", 1e6),
        "operator": ("operator_phase_ms", 1),
        "moe": ("moe_ns", 1e6),
    }[root]
    return sum(row[field[0]][leaf] / field[1] for row in trace_pair)


local_keys = (
    "layer.total", "layer.attention", "layer.moe",
    "attention.input_projection", "attention.output_projection",
    "attention.operator_wall",
    "operator.short_conv", "operator.gate_beta",
    "operator.recurrence", "operator.gated_norm",
    "moe.routed_experts", "moe.shared_experts",
)
metric_map = {
    "prefill-kernel": "operator.recurrence",
    "prefill-KDA-layer": "layer.total",
    "e2e-prefill": "ttft_ms",
    "e2e-total": "elapsed_ms",
}
groups = []
for rep in range(reps):
    arms = []
    for arm, variant in enumerate(("baseline", "amx", "baseline")):
        row = next(x for x in status["rows"] if x["rep"] == rep and x["arm"] == arm)
        pair = [x for x in measured if x["control"]["rep"] == rep
                and x["control"]["arm"] == arm]
        assert len(pair) == 2 and [x["tokens"] for x in pair] == [4096, 4096]
        assert all(x["variant"] == variant for x in pair)
        arm_data = {key: two_call(pair, key) for key in local_keys}
        arm_data["ttft_ms"] = row["ttft_ms"]
        arm_data["elapsed_ms"] = row["elapsed_ms"]
        arm_data["variant"] = variant
        arm_data["output_ids"] = row["requests"][0]["output_ids"]
        arms.append(arm_data)
    groups.append(arms)


def med(values):
    return statistics.median(values)


def summary_for(key):
    controls = [(x[0][key] + x[2][key]) / 2 for x in groups]
    candidates = [x[1][key] for x in groups]
    ratios = [a / b for a, b in zip(controls, candidates)]
    aa = [abs(x[0][key] - x[2][key]) /
          ((x[0][key] + x[2][key]) / 2) * 100 for x in groups]
    return {
        "baseline_median_ms": med(controls),
        "amx_median_ms": med(candidates),
        "paired_geometric_mean_speedup": math.exp(
            sum(math.log(r) for r in ratios) / len(ratios)
        ),
        "paired_speedup_range": [min(ratios), max(ratios)],
        "aa_max_percent": max(aa),
        "aa_median_percent": med(aa),
        "baseline_controls_ms": controls,
        "amx_ms": candidates,
        "paired_speedups": ratios,
    }


summary = {
    "profile": str(profile),
    "repetitions": reps,
    "input_tokens": 8192,
    "prefill_forwards_per_request": 2,
    "outputs_match": all(
        arm["output_ids"] == groups[0][0]["output_ids"]
        for group in groups for arm in group
    ),
    "output_ids": groups[0][0]["output_ids"],
    "seven_metrics": {
        key: summary_for(source) for key, source in metric_map.items()
    },
    "diagnostic": {key: summary_for(key) for key in local_keys},
    "raw_groups": groups,
}
(profile / "paired_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
for key, values in summary["seven_metrics"].items():
    print(key, *(f"{values[name]:.4f}" for name in (
        "baseline_median_ms", "amx_median_ms",
        "paired_geometric_mean_speedup", "aa_max_percent"
    )))
print("outputs_match", summary["outputs_match"], summary["output_ids"])
