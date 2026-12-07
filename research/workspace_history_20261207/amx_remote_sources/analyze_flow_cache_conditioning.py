"""Summarize frozen cache-control evidence by matched-window contrasts.

No kernel or model execution. Ratios are computed inside each common window ID,
then geometrically averaged across windows; pooled raw-sample medians are never
relabeled as matched-window estimates.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import math
import statistics

assert Path("/.dockerenv").exists(), "Run this analysis inside Docker"
p = argparse.ArgumentParser()
p.add_argument("--rep", type=int, default=0)
p.add_argument("--allow-partial", action="store_true")
args = p.parse_args()
root = Path("/workspace")
out = root / "reports/kda_system/flow_exploration_20261110"
source = out / f"cache_conditioning_r{args.rep}.json"
data = json.loads(source.read_text())
assert data["complete"] or args.allow_partial, "Worker not complete; --allow-partial labels an interim analysis"
STAGES = [
    "predecessor_wall_ms", "predecessor_process_cpu_ms",
    "prewarm_wall_ms", "prewarm_process_cpu_ms",
    "kda_wall_ms", "successor_wall_ms",
    "kda_successor_cycle_ms", "whole_cycle_ms",
]
ARMS = data["plan"]["arms"]

def gm(values):
    assert values and all(v > 0 for v in values), values
    return math.exp(statistics.mean(math.log(v) for v in values))

def display(value):
    return f"{value:.4f}"

def window_summary(variant):
    grouped = {}
    for sample in variant["raw_samples"]:
        grouped.setdefault(sample["window"], []).append(sample)
    result = {}
    for window, samples in sorted(grouped.items()):
        assert len(samples) == data["plan"]["calls_per_window"]
        assert sorted(s["call"] for s in samples) == list(range(data["plan"]["calls_per_window"]))
        result[str(window)] = {
            "samples": len(samples),
            **{stage: statistics.median(s[stage] for s in samples) for stage in STAGES},
        }
    return result

rows = []
for raw_row in data["rows"]:
    windows = {arm: window_summary(raw_row["variants"][arm]) for arm in ARMS}
    ids = sorted(windows[ARMS[0]], key=int)
    assert all(sorted(windows[arm], key=int) == ids for arm in ARMS)
    paired = {}
    for arm in ARMS:
        contrasts = []
        for wid in ids:
            a = windows["reference_A"][wid]
            b = windows["reference_B"][wid]
            candidate = windows[arm][wid]
            contrasts.append({
                "window": int(wid),
                "kda_reference_arithmetic_midpoint_ms": ((a["kda_wall_ms"] + b["kda_wall_ms"]) / 2.0),
                "kda_reference_A_B_ratio": a["kda_wall_ms"] / b["kda_wall_ms"],
                "kda_speedup": ((a["kda_wall_ms"] + b["kda_wall_ms"]) / 2.0) / candidate["kda_wall_ms"],
                "cycle_reference_arithmetic_midpoint_ms": ((a["kda_successor_cycle_ms"] + b["kda_successor_cycle_ms"]) / 2.0),
                "cycle_reference_A_B_ratio": a["kda_successor_cycle_ms"] / b["kda_successor_cycle_ms"],
                "cycle_speedup": ((a["kda_successor_cycle_ms"] + b["kda_successor_cycle_ms"]) / 2.0) / candidate["kda_successor_cycle_ms"],
            })
        paired[arm] = {
            "window_contrasts": contrasts,
            "kda_speedup_matched_window_GM": gm([x["kda_speedup"] for x in contrasts]),
            "cycle_speedup_matched_window_GM": gm([x["cycle_speedup"] for x in contrasts]),
            "stage_ms_median_of_window_medians": {
                stage: statistics.median(windows[arm][wid][stage] for wid in ids) for stage in STAGES
            },
            "stage_ms_windows": windows[arm],
        }
    rows.append({
        "B": raw_row["B"],
        "predecessor": raw_row["predecessor"]["name"],
        "predecessor_logical_input_bytes": raw_row["predecessor"]["bytes"],
        "state_prewarm": raw_row["state_prewarm"],
        "active_layer_state_bytes": raw_row["active_current_layer_state_bytes"],
        "initial_thread_ids_and_masks_verified": raw_row["initial_post_setup_thread_ids_alive_and_masks_unchanged"],
        "matched_window_ids": [int(wid) for wid in ids],
        "reference_A_B_kda_ratio_matched_window_GM": gm([
            windows["reference_A"][wid]["kda_wall_ms"] / windows["reference_B"][wid]["kda_wall_ms"] for wid in ids
        ]),
        "reference_A_B_cycle_ratio_matched_window_GM": gm([
            windows["reference_A"][wid]["kda_successor_cycle_ms"] /
            windows["reference_B"][wid]["kda_successor_cycle_ms"] for wid in ids
        ]),
        "arms": paired,
    })
restorations = []
by_case = {(row["B"], row["predecessor"], row["state_prewarm"]): row for row in rows}
for row in rows:
    if row["state_prewarm"]:
        continue
    warm = by_case.get((row["B"], row["predecessor"], True))
    if warm is None:
        continue
    arms = {}
    for arm in ARMS:
        cold_windows = row["arms"][arm]["stage_ms_windows"]
        warm_windows = warm["arms"][arm]["stage_ms_windows"]
        assert set(cold_windows) == set(warm_windows)
        contrasts = []
        for wid in sorted(cold_windows, key=int):
            cold = cold_windows[wid]
            restored = warm_windows[wid]
            contrasts.append({
                "window": int(wid),
                "cold_kda_ms": cold["kda_wall_ms"],
                "restored_kda_ms": restored["kda_wall_ms"],
                "cold_over_restored_kda_ratio": cold["kda_wall_ms"] / restored["kda_wall_ms"],
                "cold_cycle_ms": cold["kda_successor_cycle_ms"],
                "restored_cycle_ms": restored["kda_successor_cycle_ms"],
                "cold_over_restored_cycle_ratio": cold["kda_successor_cycle_ms"] / restored["kda_successor_cycle_ms"],
                "prewarm_wall_ms": restored["prewarm_wall_ms"],
                "prewarm_process_cpu_ms": restored["prewarm_process_cpu_ms"],
                "cold_whole_cycle_ms": cold["whole_cycle_ms"],
                "restored_whole_cycle_ms": restored["whole_cycle_ms"],
                "cold_over_restored_whole_cycle_ratio": cold["whole_cycle_ms"] / restored["whole_cycle_ms"],
            })
        arms[arm] = {
            "window_contrasts": contrasts,
            "cold_over_restored_kda_matched_window_GM": gm([c["cold_over_restored_kda_ratio"] for c in contrasts]),
            "cold_over_restored_cycle_matched_window_GM": gm([c["cold_over_restored_cycle_ratio"] for c in contrasts]),
            "cold_over_restored_whole_cycle_matched_window_GM": gm([c["cold_over_restored_whole_cycle_ratio"] for c in contrasts]),
        }
    restorations.append({"B": row["B"], "predecessor": row["predecessor"], "arms": arms})

metadata_errors = []
cache_counts = {}
for cpu, metadata in data["cpu_cache_metadata"].items():
    if "error" in metadata:
        metadata_errors.append({"cpu": cpu, "error": metadata["error"]})
    for index, entry in metadata.get("indexes", {}).items():
        if any(isinstance(value, dict) and "error" in value for value in entry.values()):
            metadata_errors.append({"cpu": cpu, "index": index, "fields": entry})
            continue
        key = (entry["level"], entry["type"], entry["size"])
        cache_counts[key] = cache_counts.get(key, 0) + 1
summary = {
    "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "worker_complete": data["complete"],
    "source": str(source.relative_to(root)),
    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "analysis_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "statistic": (
        "For each common randomized window ID: median raw call latency for each arm; "
        "reference midpoint=(median_A+median_B)/2; reference midpoint/candidate; "
        "geometric mean of these within-window ratios. Restoration compares cold/restored "
        "window medians per arm, then GM. Absolute stage displays are medians of window medians."
    ),
    "limitations": (
        "Only two within-process windows by default; no confidence intervals or fresh-process replication. "
        "Window matching aligns window IDs, not simultaneous calls. No cache eviction, DRAM bytes, "
        "frequency change, or hardware cause follows solely from input size or ratio."
    ),
    "rows": rows,
    "restorations": restorations,
    "cache_metadata_summary": {
        "selected_cpus": len(data["cpu_cache_metadata"]),
        "errors": metadata_errors,
        "level_type_size_cpu_entry_counts": [
            {"level": k[0], "type": k[1], "size": k[2], "cpu_entries": count}
            for k, count in sorted(cache_counts.items())
        ],
        "sharing_cpu_lists_remain_in_raw_result": True,
    },
}
stem = out / f"cache_conditioning_summary_r{args.rep}"
stem.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
lines = [
    "# Cache-conditioning exploratory contrasts",
    "",
    f"Worker complete: {data['complete']}. Source: `{source.name}`.",
    "",
    "Ratios use the geometric mean of within-window reference A/A midpoint-to-candidate contrasts. "
    "The A/A midpoint is the arithmetic mean of the two reference medians in the same window. "
    "Displayed milliseconds are medians of window medians; dividing them need not equal the ratio. "
    "Two within-process windows are diagnostic evidence, not a significance estimate.",
    "",
    "## Complete KDA and common-successor cycle",
    "",
    "|B|Predecessor|Prewarm|A/A core ratio|Arm|KDA ms|Core paired GM|Successor ms|KDA+successor ms|Cycle paired GM|",
    "|---:|---|---|---:|---|---:|---:|---:|---:|---:|",
]
for row in sorted(rows, key=lambda x: (x["B"], x["predecessor"], x["state_prewarm"])):
    for arm in ARMS:
        item = row["arms"][arm]
        stage = item["stage_ms_median_of_window_medians"]
        lines.append(
            f"|{row['B']}|{row['predecessor']}|{row['state_prewarm']}|"
            f"{row['reference_A_B_kda_ratio_matched_window_GM']:.4f}|{arm}|"
            f"{display(stage['kda_wall_ms'])}|{item['kda_speedup_matched_window_GM']:.4f}|"
            f"{display(stage['successor_wall_ms'])}|{display(stage['kda_successor_cycle_ms'])}|"
            f"{item['cycle_speedup_matched_window_GM']:.4f}|"
        )
lines += [
    "", "## Predecessor and optional restoration", "",
    "|B|Predecessor|Prewarm|Arm|Predecessor wall ms|Predecessor process CPU ms|Prewarm wall ms|Prewarm process CPU ms|Whole cycle ms|",
    "|---:|---|---|---|---:|---:|---:|---:|---:|",
]
for row in sorted(rows, key=lambda x: (x["B"], x["predecessor"], x["state_prewarm"])):
    for arm in ARMS:
        stage = row["arms"][arm]["stage_ms_median_of_window_medians"]
        lines.append(
            f"|{row['B']}|{row['predecessor']}|{row['state_prewarm']}|{arm}|"
            f"{display(stage['predecessor_wall_ms'])}|{display(stage['predecessor_process_cpu_ms'])}|"
            f"{display(stage['prewarm_wall_ms'])}|{display(stage['prewarm_process_cpu_ms'])}|"
            f"{display(stage['whole_cycle_ms'])}|"
        )
lines += [
    "", "## Cold-to-restored matched-window ratios", "",
    "Ratios greater than1 indicate the restored path has lower latency at that boundary. "
    "The directly timed whole cycle includes restoration cost.",
    "",
    "|B|Predecessor|Arm|Cold/restored KDA GM|Cold/restored cycle GM|Cold/restored whole cycle GM|",
    "|---:|---|---|---:|---:|---:|",
]
for row in sorted(restorations, key=lambda x: (x["B"], x["predecessor"])):
    for arm in ARMS:
        item = row["arms"][arm]
        lines.append(
            f"|{row['B']}|{row['predecessor']}|{arm}|"
            f"{item['cold_over_restored_kda_matched_window_GM']:.4f}|"
            f"{item['cold_over_restored_cycle_matched_window_GM']:.4f}|"
            f"{item['cold_over_restored_whole_cycle_matched_window_GM']:.4f}|"
        )
lines += [
    "",
    f"Cache metadata: {len(data['cpu_cache_metadata'])} selected CPUs; {len(metadata_errors)} exposed-metadata errors. "
    "Exact sharing lists and any errors remain in the raw result and derived JSON.",
    "",
    "No hardware root cause is inferred from scan size. Prewarm is a read-only state-access plus "
    "global-runtime preparation intervention. CPU time sums work across threads and must not be "
    "treated as a wall-time decomposition. Raw per-call checksums, stage clocks, randomized orders, "
    "full-ring bitwise checks and exact TID/mask receipts remain in the worker result.",
]
stem.with_suffix(".md").write_text("\n".join(lines) + "\n")
print("CACHE ANALYSIS", str(stem.with_suffix(".json")), str(stem.with_suffix(".md")), "rows", len(rows))
