"""Aggregate six fixed-variant A3B serving processes into seven paired metrics."""
from pathlib import Path
import argparse
import json
import math
import statistics

parser = argparse.ArgumentParser()
parser.add_argument("--evidence", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
KEYS = (
    "prefill_kernel_ms", "prefill_layer_ms", "e2e_prefill_ms",
    "decode_kernel_ms", "decode_layer_ms", "e2e_decode_ms", "e2e_total_ms",
)
ARMS = ("head_value_only", "head_team")
found = {}
for path in sorted(args.evidence.glob("*/status.json")):
    status = json.loads(path.read_text())
    if not status.get("complete"):
        continue
    arm, seed = status["fixed_variant"], int(status["seed"])
    if arm not in ARMS or seed not in (0, 1, 2):
        continue
    key = (arm, seed)
    assert key not in found, key
    rows = status["rows"]
    assert len(rows) == 6 and all(row["variant"] == arm for row in rows)
    assert status["output_parity"]
    medians = {name: statistics.median(row["metrics"][name] for row in rows)
               for name in KEYS}
    aa = {}
    for name in KEYS:
        aa[name] = max(
            abs(rows[j]["metrics"][name] - rows[j + 1]["metrics"][name]) /
            ((rows[j]["metrics"][name] + rows[j + 1]["metrics"][name]) / 2)
            for j in (0, 2, 4)
        )
    found[key] = {
        "status": str(path), "medians_ms": medians, "max_pair_aa": aa,
        "output_ids": rows[0]["output_ids"],
        "model_revision": status["model_revision"],
        "input_length": int(status.get("input_length", 4096)),
        "graph_binary_sha256": status["graph_receipt"]["binary_sha256"],
    }
assert set(found) == {(arm, seed) for arm in ARMS for seed in (0, 1, 2)}, found.keys()
assert len({v["model_revision"] for v in found.values()}) == 1
assert len({v["input_length"] for v in found.values()}) == 1
assert len({v["graph_binary_sha256"] for v in found.values()}) == 1
assert len({tuple(v["output_ids"]) for v in found.values()}) == 1
summary = {
    "design": "One recurrent implementation per fresh A3B server process",
    "matched_seeds": [0, 1, 2],
    "model_revision": next(iter(found.values()))["model_revision"],
    "input_length": next(iter(found.values()))["input_length"],
    "graph_binary_sha256": next(iter(found.values()))["graph_binary_sha256"],
    "all_output_ids_equal": True,
    "arms": {},
    "value_to_team": {},
    "per_seed": {},
}
for arm in ARMS:
    summary["arms"][arm] = {
        name: {
            "median_of_process_medians_ms": statistics.median(
                found[(arm, seed)]["medians_ms"][name] for seed in (0, 1, 2)),
            "process_medians_ms": [
                found[(arm, seed)]["medians_ms"][name] for seed in (0, 1, 2)],
            "max_within_process_pair_aa_pct": 100 * max(
                found[(arm, seed)]["max_pair_aa"][name] for seed in (0, 1, 2)),
        }
        for name in KEYS
    }
for name in KEYS:
    ratios = [
        found[("head_value_only", seed)]["medians_ms"][name] /
        found[("head_team", seed)]["medians_ms"][name]
        for seed in (0, 1, 2)
    ]
    summary["value_to_team"][name] = {
        "geomean_speedup": math.exp(statistics.mean(math.log(x) for x in ratios)),
        "paired_seed_ratios": ratios,
        "range": [min(ratios), max(ratios)],
    }
for seed in (0, 1, 2):
    summary["per_seed"][str(seed)] = {
        arm: found[(arm, seed)] for arm in ARMS
    }
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
print("SINGLE_ARM_AGGREGATE_COMPLETE", args.out)
for name in KEYS:
    row = summary["value_to_team"][name]
    print(name, round(row["geomean_speedup"], 4), row["paired_seed_ratios"])
