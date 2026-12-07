"""Aggregate fixed-arm serving latency with time-aligned host telemetry."""
from pathlib import Path
import json
import math
import statistics

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
METRICS = (
    "prefill_kernel_ms", "prefill_layer_ms", "e2e_prefill_ms",
    "decode_kernel_ms", "decode_layer_ms", "e2e_decode_ms", "e2e_total_ms",
)

def read_samples(name):
    return [
        json.loads(line) for line in (EVIDENCE / name).read_text().splitlines()
        if line and json.loads(line).get("kind") == "sample"
    ]

def window(samples, start, finish):
    selected = []
    for row in samples:
        overlap = max(0.0, min(finish, row["end_epoch_s"]) -
                      max(start, row["start_epoch_s"]))
        if overlap > 0:
            selected.append((row, overlap))
    assert selected, (start, finish)
    duration = sum(weight for _, weight in selected)
    def average(key):
        return sum(row[key] * weight for row, weight in selected) / duration
    def background(name):
        return sum(row["background_process_core_equiv"].get(name, 0) * weight
                   for row, weight in selected) / duration
    return {
        "sample_count": len(selected),
        "duration_covered_s": duration,
        "target_guest_core_equiv_mean": average("target_guest_core_equiv"),
        "target_guest_core_equiv_max": max(row["target_guest_core_equiv"] for row, _ in selected),
        "target_max_guest_pct_max": max(row["target_max_guest_pct"] for row, _ in selected),
        "target_busy_core_equiv_mean": average("target_busy_core_equiv"),
        "sibling_busy_core_equiv_mean": average("sibling_busy_core_equiv"),
        "sibling_busy_core_equiv_max": max(row["sibling_busy_core_equiv"] for row, _ in selected),
        "sibling_guest_core_equiv_mean": average("sibling_guest_core_equiv"),
        "qemu_core_equiv_mean": background("qemu-kvm"),
        "qemu_core_equiv_max": max(row["background_process_core_equiv"].get("qemu-kvm", 0)
                                   for row, _ in selected),
        "pouchd_core_equiv_mean": background("pouchd"),
        "host_load1_mean": average("host_load1"),
        "mem_available_gib_min": min(row["mem_available_gib"] for row, _ in selected),
        "vmstat_delta": {
            key: sum(row["vmstat_delta"].get(key, 0) for row, _ in selected)
            for key in ("pgmajfault", "pgscan_kswapd", "pgscan_direct", "pswpin", "pswpout")
        },
    }

host = read_samples("host_samples.jsonl")
sibling = read_samples("sibling_samples.jsonl")
assert host and sibling
for row in host:
    mid = (row["start_epoch_s"] + row["end_epoch_s"]) / 2
    sib = min(sibling, key=lambda x: abs(
        (x["start_epoch_s"] + x["end_epoch_s"]) / 2 - mid))
    row["sibling_busy_core_equiv"] = sib["target_busy_core_equiv"]
    row["sibling_guest_core_equiv"] = sib["target_guest_core_equiv"]

found = {}
all_outputs = set()
config_signatures = set()
for path in sorted(EVIDENCE.glob("single_arm*/status.json")):
    status = json.loads(path.read_text())
    assert status["complete"], (path, status.get("error"))
    arm = status["fixed_variant"]
    seed = status["seed"]
    assert (arm, seed) not in found
    rows = status["rows"]
    assert len(rows) == 6 and status["output_parity"]
    assert status["input_length"] == 8192
    assert len(status["coverage"]) == 6
    assert all(x["prefill_calls"] == 2 and x["decode_calls"] == 31 and
               x["core_variants"] == [arm] for x in status["coverage"].values())
    config_signatures.add((status["model_revision"], status["image_digest"],
                           status["graph_receipt"]["binary_sha256"]))
    all_outputs.add(tuple(rows[0]["output_ids"]))
    enriched = []
    for row in rows:
        prefill_end = row["started_epoch_s"] + row["ttft_ms"] / 1000
        enriched.append({
            "arm": row["arm"],
            "started_epoch_s": row["started_epoch_s"],
            "finished_epoch_s": row["finished_epoch_s"],
            "metrics": row["metrics"],
            "host_prefill": window(host, row["started_epoch_s"], prefill_end),
            "host_total": window(host, row["started_epoch_s"], row["finished_epoch_s"]),
        })
    found[(arm, seed)] = {
        "path": str(path),
        "rows": enriched,
        "median_metrics_ms": {
            key: statistics.median(row["metrics"][key] for row in rows)
            for key in METRICS
        },
        "max_aa": {
            key: max(
                abs(rows[i]["metrics"][key] - rows[i + 1]["metrics"][key]) /
                ((rows[i]["metrics"][key] + rows[i + 1]["metrics"][key]) / 2)
                for i in (0, 2, 4)
            )
            for key in METRICS
        },
    }
assert set(found) == {
    ("head_value_only", 0), ("head_team", 0),
    ("head_team", 1), ("head_value_only", 1),
}
assert len(config_signatures) == 1, config_signatures
summary = {
    "status_count": len(found),
    "all_outputs_equal": len(all_outputs) == 1,
    "per_process": {f"{arm}_{seed}": record for (arm, seed), record in found.items()},
    "speedup_A_to_T": {},
}
for key in METRICS:
    paired = [
        found[("head_value_only", seed)]["median_metrics_ms"][key] /
        found[("head_team", seed)]["median_metrics_ms"][key]
        for seed in (0, 1)
    ]
    summary["speedup_A_to_T"][key] = {
        "paired": paired,
        "geomean": math.exp(statistics.mean(math.log(x) for x in paired)),
        "max_aa_pct": 100 * max(record["max_aa"][key] for record in found.values()),
    }
out = HERE / "summary.json"
out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
print("OUTPUTS_EQUAL", summary["all_outputs_equal"])
for key, row in summary["speedup_A_to_T"].items():
    print(key, "speedup", round(row["geomean"], 4),
          "paired", [round(x, 4) for x in row["paired"]],
          "max_aa_pct", round(row["max_aa_pct"], 2))
for (arm, seed), record in found.items():
    print("PROCESS", arm, seed)
    for row in record["rows"]:
        env = row["host_prefill"]
        print(row["arm"], round(row["metrics"]["prefill_kernel_ms"], 3),
              "guest_core", round(env["target_guest_core_equiv_mean"], 3),
              "guest_max_cpu_pct", round(env["target_max_guest_pct_max"], 2),
              "sibling_busy", round(env["sibling_busy_core_equiv_mean"], 2),
              "qemu_cores", round(env["qemu_core_equiv_mean"], 2),
              "majfault", env["vmstat_delta"]["pgmajfault"],
              "pgscan", env["vmstat_delta"]["pgscan_direct"] +
                        env["vmstat_delta"]["pgscan_kswapd"])
