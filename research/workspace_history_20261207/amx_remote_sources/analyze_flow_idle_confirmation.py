"""Read-only measurement analysis; arithmetic A/A midpoint then matched-window GM."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import math
import statistics

assert Path("/.dockerenv").exists()
parser = argparse.ArgumentParser()
parser.add_argument("--rep", type=int, choices=[1, 2], nargs="+", default=[1, 2])
parser.add_argument("--allow-partial", action="store_true")
args = parser.parse_args()
ROOT = Path("/workspace")
OUT = ROOT / "reports/kda_system/flow_exploration_20261110"

def gm(values):
    assert values and all(value > 0 for value in values)
    return math.exp(statistics.mean(math.log(value) for value in values))

def analyze(rep):
    path = OUT / f"idle_confirmation_r{rep}.json"
    data = json.loads(path.read_text())
    assert data["complete"] or args.allow_partial
    def gm(values):
        assert values and all(value > 0 for value in values)
        return math.exp(statistics.mean(math.log(value) for value in values))
    def windows(variant):
        result = {}
        for win in variant:
            samples = win["raw_samples"]
            assert len(samples) == data["plan"]["calls_per_window"]
            assert sorted(x["call"] for x in samples) == list(range(len(samples)))
            result[str(win["window"])] = {
                key: statistics.median(x[key] for x in samples)
                for key in samples[0]
                if key.endswith("_ms")
            }
        return result
    rows = []
    for raw in data["rows"]:
        kind = raw["kind"]
        metric = "dispatch_wall_ms" if kind == "bare_marker" else "work_outer_wall_ms"
        by_arm = {arm: windows(value) for arm, value in raw["variants"].items()}
        ids = sorted(by_arm["reference_A"], key=int)
        assert all(sorted(value, key=int) == ids for value in by_arm.values())
        arms = {}
        for arm, values in by_arm.items():
            pairs = []
            for wid in ids:
                a = by_arm["reference_A"][wid]
                b = by_arm["reference_B"][wid]
                candidate = values[wid]
                pairs.append({
                    "window": int(wid),
                    "reference_arithmetic_midpoint_ms": (a[metric] + b[metric]) / 2,
                    "candidate_ms": candidate[metric],
                    "ratio": ((a[metric] + b[metric]) / 2) / candidate[metric],
                    "reference_A_over_B": a[metric] / b[metric],
                    "ratio_vs_A": a[metric] / candidate[metric],
                    "ratio_vs_B": b[metric] / candidate[metric],
                    "outer_cycle_ratio": (
                        (a["outer_call_successor_cycle_ms"] + b["outer_call_successor_cycle_ms"]) / 2
                    ) / candidate["outer_call_successor_cycle_ms"],
                    "candidate_slower_than_both_references": candidate[metric] > max(a[metric], b[metric]),
                    "candidate_faster_than_both_references": candidate[metric] < min(a[metric], b[metric]),
                })
            stage_names = values[ids[0]].keys()
            arms[arm] = {
                "matched_window_ratio_GM": gm([x["ratio"] for x in pairs]),
                "outer_cycle_matched_window_ratio_GM": gm([x["outer_cycle_ratio"] for x in pairs]),
                "ratio_vs_A_GM": gm([x["ratio_vs_A"] for x in pairs]),
                "ratio_vs_B_GM": gm([x["ratio_vs_B"] for x in pairs]),
                "slower_than_both_in_every_window": all(x["candidate_slower_than_both_references"] for x in pairs),
                "faster_than_both_in_every_window": all(x["candidate_faster_than_both_references"] for x in pairs),
                "window_pairs": pairs,
                "stage_ms_windows": values,
                "stage_ms_median_of_window_medians": {
                    stage: statistics.median(values[wid][stage] for wid in ids) for stage in stage_names
                },
            }
        rows.append({
            "kind": kind, "geometry": raw["geometry"], "condition": raw["condition"],
            "metric": metric, "matched_window_ids": [int(w) for w in ids],
            "reference_A_B_metric_ratio_GM": gm([
                by_arm["reference_A"][wid][metric] / by_arm["reference_B"][wid][metric] for wid in ids
            ]),
            "initial_TIDs_masks_checked": raw["initial_TIDs_alive_masks_unchanged"],
            "arms": arms,
        })
    def geometry_key(row):
        return (row["kind"], row["geometry"].get("B", 0))
    by_case = {(geometry_key(row), row["condition"]["name"]): row for row in rows}
    delays = []
    order_pairs = []
    for row in rows:
        if row["condition"]["name"] == "no_delay":
            continue
        base = by_case.get((geometry_key(row), "no_delay"))
        if base is None:
            continue
        contrast = {}
        for arm in row["arms"]:
            values = row["arms"][arm]["stage_ms_windows"]
            original = base["arms"][arm]["stage_ms_windows"]
            assert set(values) == set(original)
            items = []
            for wid in sorted(values, key=int):
                items.append({
                    "window": int(wid),
                    "no_delay_metric_ms": original[wid][row["metric"]],
                    "condition_metric_ms": values[wid][row["metric"]],
                    "condition_over_no_delay_latency": values[wid][row["metric"]] / original[wid][row["metric"]],
                    "condition_over_no_delay_outer_cycle_latency":
                        values[wid]["outer_call_successor_cycle_ms"] / original[wid]["outer_call_successor_cycle_ms"],
                    "actual_sleep_wall_ms": values[wid]["actual_sleep_wall_ms"],
                })
            contrast[arm] = {
                "condition_over_no_delay_latency_GM": gm([x["condition_over_no_delay_latency"] for x in items]),
                "condition_over_no_delay_outer_cycle_latency_GM": gm([
                    x["condition_over_no_delay_outer_cycle_latency"] for x in items
                ]),
                "windows": items,
            }
        delays.append({"kind": row["kind"], "geometry": row["geometry"], "condition": row["condition"], "arms": contrast})
        if row["condition"]["order"] != "before_add":
            continue
        after_name = row["condition"]["name"].replace("before_add", "after_add")
        after = by_case.get((geometry_key(row), after_name))
        if after is None:
            continue
        contrast = {}
        for arm in row["arms"]:
            before_values = row["arms"][arm]["stage_ms_windows"]
            after_values = after["arms"][arm]["stage_ms_windows"]
            items = []
            for wid in sorted(before_values, key=int):
                items.append({
                    "window": int(wid),
                    "before_add_metric_ms": before_values[wid][row["metric"]],
                    "after_add_metric_ms": after_values[wid][row["metric"]],
                    "after_over_before_latency": after_values[wid][row["metric"]] / before_values[wid][row["metric"]],
                    "after_over_before_outer_cycle_latency":
                        after_values[wid]["outer_call_successor_cycle_ms"] / before_values[wid]["outer_call_successor_cycle_ms"],
                })
            contrast[arm] = {
                "after_add_over_before_add_latency_GM": gm([x["after_over_before_latency"] for x in items]),
                "after_add_over_before_add_outer_cycle_latency_GM": gm([
                    x["after_over_before_outer_cycle_latency"] for x in items
                ]),
                "windows": items,
            }
        order_pairs.append({"kind": row["kind"], "geometry": row["geometry"],
                            "delay_ms": row["condition"]["delay_ms"], "arms": contrast})
    summary = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "worker_complete": data["complete"],
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "analysis_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "model_launch_binding": data["plan"]["model_launch_binding"],
        "statistic": "Per window: arithmetic(Amedian,Bmedian)/candidate median; GM of window ratios. Absolute ms are medians of window medians.",
        "interpretation": (
            "KDA metric is complete call wall; marker metric is inner uninstrumented dispatch wall on a separate private registry. "
            "Marker outer API wall and its direct successor cycle are distinct boundaries. "
            "A repeatable marker effect removes KDA state/arithmetic as necessary causes, not all cache/scheduler/frequency causes. "
            "Matched windows share IDs, not simultaneous execution; two within-process windows are exploratory."
        ),
        "rows": rows, "delay_vs_zero": delays, "after_vs_before_add": order_pairs,
    }
    stem = OUT / f"idle_confirmation_summary_r{rep}"
    stem.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = [
        "# Model-matched idle-order controls", "",
        f"Worker complete: {data['complete']}. OMP_PROC_BIND=false; SG ascending OMP assignment and round-robin dedicated pools.",
        "",
        "Every ratio uses arithmetic mean of A/A medians inside a common window, followed by geometric mean over windows. "
        "Absolute milliseconds are medians of window medians; their quotient need not equal the ratio.",
        "",
        "|Kind|B/tasks|Condition|A/A metric ratio|Arm|Metric ms|Paired GM|Outer work ms|Successor ms|Direct outer cycle ms|Cycle GM|",
        "|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(rows, key=lambda x: (geometry_key(x), x["condition"]["name"])):
        for arm, value in row["arms"].items():
            stage = value["stage_ms_median_of_window_medians"]
            count = row["geometry"].get("B", row["geometry"].get("tasks"))
            lines.append(
                f"|{row['kind']}|{count}|{row['condition']['name']}|{row['reference_A_B_metric_ratio_GM']:.4f}|"
                f"{arm}|{stage[row['metric']]:.4f}|{value['matched_window_ratio_GM']:.4f}|"
                f"{stage['work_outer_wall_ms']:.4f}|{stage['successor_wall_ms']:.4f}|"
                f"{stage['outer_call_successor_cycle_ms']:.4f}|{value['outer_cycle_matched_window_ratio_GM']:.4f}|"
            )
    lines += [
        "", "## Delay relative to zero", "",
        "Ratios greater than1 mean the injected delay increases that measured latency; the delay itself is excluded from work and direct outer-cycle timers.",
        "",
        "|Kind|B/tasks|Condition|Arm|Condition/zero metric GM|Condition/zero outer cycle GM|",
        "|---|---:|---|---|---:|---:|",
    ]
    for row in sorted(delays, key=lambda x: (geometry_key(x), x["condition"]["name"])):
        for arm, value in row["arms"].items():
            lines.append(
                f"|{row['kind']}|{row['geometry'].get('B', row['geometry'].get('tasks'))}|"
                f"{row['condition']['name']}|{arm}|{value['condition_over_no_delay_latency_GM']:.4f}|"
                f"{value['condition_over_no_delay_outer_cycle_latency_GM']:.4f}|"
            )
    lines += [
        "", "## Delay after versus before the add", "",
        "|Kind|B/tasks|Delay ms|Arm|After/before metric GM|After/before outer cycle GM|",
        "|---|---:|---:|---|---:|---:|",
    ]
    for row in sorted(order_pairs, key=lambda x: (geometry_key(x), x["delay_ms"])):
        for arm, value in row["arms"].items():
            lines.append(
                f"|{row['kind']}|{row['geometry'].get('B', row['geometry'].get('tasks'))}|"
                f"{row['delay_ms']}|{arm}|{value['after_add_over_before_add_latency_GM']:.4f}|"
                f"{value['after_add_over_before_add_outer_cycle_latency_GM']:.4f}|"
            )
    lines += [
        "",
        "Raw stages, actual sleep durations, allocation/preparation clocks, every marker check, full-ring KDA checks, "
        "TID/mask receipts and source/library hashes remain in the worker result. This analysis does not infer a hardware cause or significance from the default two windows.",
    ]
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("IDLE ANALYSIS", str(stem.with_suffix(".json")), str(stem.with_suffix(".md")), "rows", len(rows))
    
    return summary

summaries = [analyze(rep) for rep in args.rep]
if len(summaries) > 1:
    joined = []
    keys = [(row["kind"], row["geometry"].get("B", 0), row["condition"]["name"]) for row in summaries[0]["rows"]]
    indexes = [{(row["kind"], row["geometry"].get("B", 0), row["condition"]["name"]): row for row in s["rows"]} for s in summaries]
    for key in keys:
        assert all(key in index for index in indexes)
        rows = [index[key] for index in indexes]
        arms = {}
        for arm in rows[0]["arms"]:
            items = [row["arms"][arm] for row in rows]
            arms[arm] = {
                "fresh_process_ratios": [item["matched_window_ratio_GM"] for item in items],
                "ratio_fresh_process_GM": gm([item["matched_window_ratio_GM"] for item in items]),
                "cycle_ratio_fresh_process_GM": gm([item["outer_cycle_matched_window_ratio_GM"] for item in items]),
                "slower_than_both_refs_every_window_every_process": all(item["slower_than_both_in_every_window"] for item in items),
                "faster_than_both_refs_every_window_every_process": all(item["faster_than_both_in_every_window"] for item in items),
                "stage_ms_median_of_process_summaries": {
                    stage: statistics.median(item["stage_ms_median_of_window_medians"][stage] for item in items)
                    for stage in items[0]["stage_ms_median_of_window_medians"]
                },
            }
        joined.append({"kind": key[0], "B": key[1], "condition": key[2], "metric": rows[0]["metric"], "arms": arms})
    delay_joined = []
    delay_keys = [(row["kind"], row["geometry"].get("B", 0), row["condition"]["name"]) for row in summaries[0]["delay_vs_zero"]]
    delay_indexes = [{(row["kind"], row["geometry"].get("B", 0), row["condition"]["name"]): row for row in s["delay_vs_zero"]} for s in summaries]
    for key in delay_keys:
        rows = [index[key] for index in delay_indexes]
        arms = {}
        for arm in rows[0]["arms"]:
            ratios = [row["arms"][arm]["condition_over_no_delay_latency_GM"] for row in rows]
            arms[arm] = {"fresh_process_own_latency_ratios": ratios, "condition_over_zero_fresh_process_GM": gm(ratios)}
        delay_joined.append({"kind": key[0], "B": key[1], "condition": key[2], "arms": arms})
    combined = {
        "fresh_process_reps": args.rep,
        "all_workers_complete": all(s["worker_complete"] for s in summaries),
        "input_hashes": [s["source_sha256"] for s in summaries],
        "statistic": "Within each process/window arithmetic A/A midpoint/candidate; GM windows then equal-weight GM fresh processes.",
        "pilot_is_selection_only": True, "rows": joined, "delay_vs_zero": delay_joined,
    }
    dest = OUT / "idle_confirmation_combined.json"
    dest.write_text(json.dumps(combined, indent=2) + "\n")
    lines = ["# Selected fresh-process idle confirmation", "",
             "Pilot observations selected these contrasts and are excluded from the confirmation aggregate.",
             "Ratios use arithmetic A/A midpoint inside each window, GM windows within process, then equal-weight GM across the fresh processes.",
             "", "|Kind|B/tasks|Condition|Arm|Fresh-process ratios|Combined GM|Combined outer-cycle GM|",
             "|---|---:|---|---|---|---:|---:|"]
    for row in joined:
        for arm, item in row["arms"].items():
            if arm.startswith("reference"):
                continue
            ratios = ",".join(f"{r:.4f}" for r in item["fresh_process_ratios"])
            lines.append(f"|{row['kind']}|{row['B'] or 32}|{row['condition']}|{arm}|{ratios}|{item['ratio_fresh_process_GM']:.4f}|{item['cycle_ratio_fresh_process_GM']:.4f}|")
    lines += ["", "Delay/zero own-latency ratios greater than1 indicate an idle-dependent penalty at the measured work boundary.", "",
              "|Kind|B/tasks|Arm|Fresh-process own-latency ratios|Combined delay/zero GM|",
              "|---|---:|---|---|---:|"]
    for row in delay_joined:
        for arm, item in row["arms"].items():
            ratios = ",".join(f"{r:.4f}" for r in item["fresh_process_own_latency_ratios"])
            lines.append(f"|{row['kind']}|{row['B'] or 32}|{arm}|{ratios}|{item['condition_over_zero_fresh_process_GM']:.4f}|")
    lines += ["", "Two fresh-process confirmations establish repeatability of these selected contrasts; they do not identify a unique hardware cause. Raw timings and bitwise/TID/mask receipts remain unchanged."]
    (OUT / "idle_confirmation_combined.md").write_text("\n".join(lines) + "\n")
    print("IDLE CONFIRMATION COMBINED", str(dest))
