"""Analyze fresh-process A3B 8K recurrent-core ablation without hiding A/A failures."""
from pathlib import Path
import json
import math
import statistics
import sys

folder = Path(sys.argv[1])
records = [json.loads(p.read_text()) for p in sorted(folder.glob("core_ablation_2x4k_pool_aa_rep*.json"))]
assert len(records) >= 2
assert all(x["complete"] for x in records)
assert len({x["rep"] for x in records}) == len(records)
for key in ("source_sha256", "trace_sha256", "baseline_binary_sha256",
            "candidate_binary_sha256", "pool_binary_sha256", "configs", "geometry"):
    assert all(x[key] == records[0][key] for x in records), key
names = list(records[0]["configs"])
assert all(len(x["windows"]) == 11 for x in records)
assert all(w["pool_misses"] == 0 for r in records for w in r["windows"])
assert all(set(w["samples"]) == set(names) for r in records for w in r["windows"])

def gm(items):
    return math.exp(statistics.mean(math.log(x) for x in items))

def med(items):
    return statistics.median(items)

aa_by_process = []
candidate_aa_by_process = []
for r in records:
    deviations = []
    candidate_deviations = []
    for w in r["windows"]:
        a = w["samples"]["gpu_flow_A"]["median_ms"]
        b = w["samples"]["gpu_flow_B"]["median_ms"]
        deviations.append(abs(a-b) / ((a+b)/2) * 100)
        ca = w["samples"]["amx_C32_selected"]["median_ms"]
        cb = w["samples"]["amx_C32_selected_B"]["median_ms"]
        candidate_deviations.append(abs(ca-cb) / ((ca+cb)/2) * 100)
    aa_by_process.append(dict(rep=r["rep"], max_percent=max(deviations),
                              median_percent=med(deviations), values=deviations))
    candidate_aa_by_process.append(
        dict(rep=r["rep"], max_percent=max(candidate_deviations),
             median_percent=med(candidate_deviations), values=candidate_deviations))

arms = {}
for name in names:
    process_medians = []
    paired_vs_baseline = []
    paired_vs_selected = []
    for r in records:
        arm_values, baseline_ratios, selected_ratios = [], [], []
        for w in r["windows"]:
            samples = w["samples"]
            arm = samples[name]["median_ms"]
            base = (samples["gpu_flow_A"]["median_ms"] +
                    samples["gpu_flow_B"]["median_ms"]) / 2
            selected = samples["amx_C32_selected"]["median_ms"]
            arm_values.append(arm)
            baseline_ratios.append(base / arm)
            selected_ratios.append(arm / selected)
        process_medians.append(med(arm_values))
        paired_vs_baseline.append(med(baseline_ratios))
        paired_vs_selected.append(med(selected_ratios))
    arms[name] = dict(
        latency_median_ms=med(process_medians),
        latency_process_medians_ms=process_medians,
        speedup_vs_gpu_flow_gmean=gm(paired_vs_baseline),
        speedup_vs_gpu_flow_process_medians=paired_vs_baseline,
        slowdown_if_selected_replaced_gmean=gm(paired_vs_selected),
        slowdown_if_selected_replaced_process_medians=paired_vs_selected,
        max_output_nrms=max(r["validation"][name]["output"]["normalized_rms"]
                            for r in records),
        max_state_nrms=max(r["validation"][name]["state"]["normalized_rms"]
                           for r in records),
    )
summary = dict(
    input=records[0]["input"], geometry=records[0]["geometry"],
    independent_processes=len(records),
    windows_per_process=11, timed_calls_per_arm_per_window=3,
    all_AA_max_below_5_percent=all(x["max_percent"] <= 5 for x in aa_by_process),
    aa_by_process=aa_by_process,
    candidate_aa_by_process=candidate_aa_by_process,
    all_candidate_AA_max_below_5_percent=all(x["max_percent"] <= 5 for x in candidate_aa_by_process),
    arms=arms,
    source_sha256=records[0]["source_sha256"],
    trace_sha256=records[0]["trace_sha256"],
    baseline_binary_sha256=records[0]["baseline_binary_sha256"],
    candidate_binary_sha256=records[0]["candidate_binary_sha256"],
    pool_binary_sha256=records[0]["pool_binary_sha256"],
    all_timed_pool_misses_zero=True,
)
(folder / "core_ablation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("GPU A/A process maxima:", [(x["rep"], round(x["max_percent"], 2))
                                  for x in aa_by_process])
print("AMX A/A process maxima:", [(x["rep"], round(x["max_percent"], 2))
                                  for x in candidate_aa_by_process])
for name, values in arms.items():
    print(name, round(values["latency_median_ms"], 3),
          round(values["speedup_vs_gpu_flow_gmean"], 3),
          round(values["slowdown_if_selected_replaced_gmean"], 3),
          round(values["max_output_nrms"], 6),
          round(values["max_state_nrms"], 6))
