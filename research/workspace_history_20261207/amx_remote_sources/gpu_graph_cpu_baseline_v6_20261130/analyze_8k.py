"""Aggregate the two real 4K EXTEND calls of each 8K A3B request."""
from pathlib import Path
import json
import statistics
import sys

profile = Path(sys.argv[1])
trace = [json.loads(x) for x in (profile / "layer_trace.jsonl").read_text().splitlines() if x.strip()]
status = json.loads((profile / "status.json").read_text())
assert status["complete"], status.get("error")
reps = status["repetitions"]
measured = [x for x in trace if x["control"]["phase"] == "measurement"]
assert len(measured) == 2 * reps

keys = (
    "layer.total", "layer.attention_prepare", "layer.attention", "layer.attention_finish",
    "layer.ffn_prepare", "layer.moe", "layer.ffn_finish",
    "attention.input_projection", "attention.metadata", "attention.operator_wall",
    "attention.output_projection", "attention.total",
    "operator.prepare", "operator.short_conv", "operator.gate_beta",
    "operator.recurrence", "operator.gated_norm",
    "operator.q_norm", "operator.k_norm", "operator.gate_prefix_core",
    "operator.diagonal", "operator.inter_inverse", "operator.recompute",
    "operator.state_update", "operator.readout",
    "moe.shared_experts", "moe.router_projection", "moe.routing_topk",
    "moe.routed_experts",
)


def get(row, key):
    root, leaf = key.split(".", 1)
    table = {
        "layer": row["layer_ns"],
        "attention": row["attention_ns"],
        "operator": row["operator_phase_ms"],
        "moe": row["moe_ns"],
    }[root]
    value = table[leaf]
    return value if root == "operator" else value / 1e6


groups = []
for rep in range(reps):
    pair = [x for x in measured if x["control"]["rep"] == rep]
    assert len(pair) == 2 and [x["tokens"] for x in pair] == [4096, 4096], pair
    assert [x["extend_prefix_lens_cpu"] for x in pair] == [[0], [4096]], pair
    groups.append({key: sum(get(row, key) for row in pair) for key in keys})

def median(values):
    return round(statistics.median(values), 4)


summary = {
    "source_profile": str(profile),
    "input_tokens": 8192,
    "serving_prefill_calls": 2,
    "chunk_tokens": [4096, 4096],
    "repetitions": reps,
    "metric_ms": {key: median([group[key] for group in groups]) for key in keys},
    "metric_pct_of_layer": {
        key: median([100 * group[key] / group["layer.total"] for group in groups])
        for key in keys if key != "layer.total"
    },
    "e2e_request_ms": median([row["elapsed_ms"] for row in status["rows"]]),
    "e2e_request_range_ms": [
        min(row["elapsed_ms"] for row in status["rows"]),
        max(row["elapsed_ms"] for row in status["rows"]),
    ],
    "output_ids": [row["requests"][0]["output_ids"] for row in status["rows"]],
    "raw_groups": groups,
}
(profile / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
