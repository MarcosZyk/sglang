"""Accepted fresh-process summaries for the new complete-core ablation and K3 layer."""
from pathlib import Path
import datetime, hashlib, json, math, statistics
assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
OUT = ROOT / "reports/kda_system/serving_layer_ablation_20261126"
def gm(values):
    return math.exp(statistics.mean(math.log(x) for x in values))
def read_workers(part):
    paths = sorted((OUT / part).glob("worker_r*.json"), key=lambda p:int(p.stem.split("_r")[-1]))
    docs = [(int(p.stem.split("_r")[-1]), json.loads(p.read_text())) for p in paths]
    assert all(d["complete"] and d["rep"] == n for n,d in docs)
    return docs
def gather(part, metrics, baseline, optimized, case_key="case"):
    docs = read_workers(part)
    names = list(dict.fromkeys(row[case_key] for _,d in docs for row in d["rows"]))
    out = {}
    for case in names:
        candidates = [(n, next(row for row in d["rows"] if row[case_key] == case))
                      for n,d in docs if any(row[case_key] == case for row in d["rows"])]
        accepted = [(n,row) for n,row in candidates if row["aa_pass"]][:3]
        entry = {
            "accepted_reps": [n for n,_ in accepted],
            "rejected_reps": [n for n,row in candidates if not row["aa_pass"]],
            "available_accepted": len([1 for _,row in candidates if row["aa_pass"]]),
            "complete": len(accepted) == 3,
            "all_reps": [n for n,_ in candidates],
            "metrics": {},
        }
        if accepted:
            for metric in metrics:
                values = []
                for n,row in accepted:
                    if part == "ablation":
                        v = row["medians_ms"]
                        baseline_ms = statistics.median(v[a] for a in baseline)
                        final_ms = statistics.median(v[a] for a in optimized)
                        arms = dict(v)
                    else:
                        v = row["medians"]
                        baseline_ms = statistics.median(v[a][metric] for a in baseline)
                        final_ms = statistics.median(v[a][metric] for a in optimized)
                        arms = {a:v[a][metric] for a in v}
                    values.append(dict(rep=n, baseline_ms=baseline_ms, optimized_ms=final_ms,
                                       ratio=baseline_ms/final_ms, arms_ms=arms,
                                       aa_deviation=row["aa_deviation"]))
                entry["metrics"][metric] = {
                    "processes": values,
                    "baseline_median_ms": statistics.median(x["baseline_ms"] for x in values),
                    "optimized_median_ms": statistics.median(x["optimized_ms"] for x in values),
                    "paired_gm": gm([x["ratio"] for x in values]),
                    "process_ratio_range": [min(x["ratio"] for x in values), max(x["ratio"] for x in values)],
                }
        out[case] = entry
    return out
ablation = gather("ablation", ["complete_kda_ms"], ["port_A","port_B"], ["final_A","final_B"])
k3 = gather("k3_layer", ["layer_ms","core_ms","prepare_ms","finish_ms"], ["port_A","port_B"], ["final_A","final_B"])
all_complete = all(x["complete"] for x in ablation.values()) and all(x["complete"] for x in k3.values())
summary = {
    "complete": all_complete,
    "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "ablation": ablation,
    "k3_layer": k3,
    "method": "First three accepted fresh processes per case in repetition order. A process/case is accepted when both adjacent same-binary A/A complete-call deviations are <=5%. All rejected repetitions remain on disk. Ratios use matched process medians before geometric averaging.",
    "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
dest = OUT / "kernel_layer_summary.json"
dest.write_text(json.dumps(summary,indent=2)+"\n")
lines = ["# Final KDA ablation and Kimi-K3 layer0", "", summary["method"], ""]
lines += ["## Complete A3B KDA ablation (64 cores)", "",
          "|case|accepted reps|tuned port ms|final AMX ms|paired gain|owner C64 ms|base owner C32 ms|row off ms|coeff off ms|BF16 off ms|",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
for case,entry in ablation.items():
    if not entry["metrics"]:
        continue
    m = entry["metrics"]["complete_kda_ms"]
    def med(arm):
        return statistics.median(x["arms_ms"][arm] for x in m["processes"])
    lines.append(f"|{case}|{entry['accepted_reps']}|{m['baseline_median_ms']:.3f}|{m['optimized_median_ms']:.3f}|{m['paired_gm']:.3f}x|{med('owner_C64'):.3f}|{med('base_owner'):.3f}|{med('row_off'):.3f}|{med('coefficient_off'):.3f}|{med('direct_bf16_off'):.3f}|")
lines += ["", "## Complete trained Kimi-K3 decoder layer0 (64 cores)", "",
          "|case|accepted reps|port layer ms|final layer ms|layer gain|port KDA ms|final KDA ms|KDA gain|",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
for case,entry in k3.items():
    if not entry["metrics"]:
        continue
    layer = entry["metrics"]["layer_ms"]
    core = entry["metrics"]["core_ms"]
    lines.append(f"|{case}|{entry['accepted_reps']}|{layer['baseline_median_ms']:.3f}|{layer['optimized_median_ms']:.3f}|{layer['paired_gm']:.3f}x|{core['baseline_median_ms']:.3f}|{core['optimized_median_ms']:.3f}|{core['paired_gm']:.3f}x|")
lines += ["", f"Complete={all_complete}. Raw process records and numerical checks remain under the ablation/ and k3_layer/ subdirectories.", ""]
(OUT / "KERNEL_LAYER_RESULTS.md").write_text("\n".join(lines))
print("KERNEL/LAYER ANALYSIS", "COMPLETE", all_complete,
      "ABLATION", {k:v["accepted_reps"] for k,v in ablation.items()},
      "K3", {k:v["accepted_reps"] for k,v in k3.items()}, flush=True)
