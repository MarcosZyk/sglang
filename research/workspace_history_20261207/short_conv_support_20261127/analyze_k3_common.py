"""Audit trained Kimi-K3 layer0 KDA-core comparison with common direct convolution."""
from pathlib import Path
import datetime
import hashlib
import json
import math
import statistics

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
REPORT = ROOT / "reports/kda_system/short_conv_support_20261127/k3_common_conv_layer"
NAMES = ("chat_square", "large_observation", "ragged_batch", "replayed_decode_b4")
METRICS = ("layer_ms", "core_ms", "conv_ms", "prepare_ms", "finish_ms")

def gm(values):
    values = list(values)
    assert values and all(math.isfinite(x) and x > 0 for x in values)
    return math.exp(statistics.mean(math.log(x) for x in values))

workers = []
for path in sorted(REPORT.glob("worker_r*.json")):
    item = json.loads(path.read_text())
    assert item["complete"] and item["layer"] == 0
    assert item["source_sha256"] == hashlib.sha256((ROOT / "research/kda_system/short_conv_support_20261127/k3_common_conv_layer.py").read_bytes()).hexdigest()
    workers.append(item)
assert workers
by_case = {name: [] for name in NAMES}
for worker in workers:
    for row in worker["rows"]:
        assert row["case"] in by_case
        assert all(z["untouched"] and all(v["finite"] and v["normalized_rms"] < .02 for v in z.values() if isinstance(v, dict)) for z in row["checks"].values())
        by_case[row["case"]].append((worker["rep"], row))
cases = {}
for name in NAMES:
    accepted = sorted((rep, row) for rep, row in by_case[name] if row["aa_pass"])[:3]
    rejected = sorted(rep for rep, row in by_case[name] if not row["aa_pass"])
    if len(accepted) < 3:
        print("INSUFFICIENT", name, "accepted", [rep for rep, _ in accepted], "rejected", rejected, flush=True)
        continue
    metrics = {}
    for metric in METRICS:
        pairs = []
        for rep, row in accepted:
            m = row["medians"]
            baseline = statistics.mean(m[arm][metric] for arm in ("port_A", "port_B"))
            candidate = statistics.mean(m[arm][metric] for arm in ("final_A", "final_B"))
            pairs.append(dict(rep=rep, baseline_ms=baseline, candidate_ms=candidate,
                              ratio=baseline/candidate,
                              port_aa=row["aa_deviation"]["port"],
                              final_aa=row["aa_deviation"]["final"]))
        metrics[metric] = dict(
            baseline_median_ms=statistics.median(p["baseline_ms"] for p in pairs),
            candidate_median_ms=statistics.median(p["candidate_ms"] for p in pairs),
            paired_gm=gm(p["ratio"] for p in pairs),
            gain_min=min(p["ratio"] for p in pairs),
            gain_max=max(p["ratio"] for p in pairs),
            pairs=pairs)
    cases[name] = dict(accepted_reps=[rep for rep, _ in accepted], rejected_reps=rejected,
                       lengths=accepted[0][1]["lengths"], batch=accepted[0][1]["batch"],
                       metrics=metrics)
assert len(cases) == 4, "Run additional fresh Docker process repetitions before final analysis"
prefill = [name for name in NAMES if name != "replayed_decode_b4"]
def phase_gm(names, metric):
    return gm(p["ratio"] for name in names for p in cases[name]["metrics"][metric]["pairs"])
seven = {
    "prefill-kernel": phase_gm(prefill, "core_ms"),
    "prefill-KDA-layer": phase_gm(prefill, "layer_ms"),
    "e2e-prefill": None,
    "decode-kernel": phase_gm(("replayed_decode_b4",), "core_ms"),
    "decode-KDA-layer": phase_gm(("replayed_decode_b4",), "layer_ms"),
    "e2e-decode": None,
    "e2e-total": None,
}
result = dict(complete=True, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
              model="moonshotai/Kimi-K3", revision=workers[0]["revision"],
              scope="One trained dense decoder layer0; one-token replayed decode uses prefill-style convolution; no full K3 serving",
              common_conv_binary_sha256=workers[0]["binaries"]["direct_conv"],
              worker_source_sha256=workers[0]["source_sha256"],
              analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              fresh_processes=len(workers), cases=cases, seven_metrics=seven)
(REPORT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
lines = ["# Kimi-K3 layer0 with common direct short convolution", "",
         "Both KDA core arms use the same trained FP32-weight W4 direct convolution. The selected three fresh Docker processes per case pass the predeclared 5% full-layer A/A gate and the saved normalized-RMS oracle checks. The replayed decode case uses the layer harness's prefill-style convolution; no K3 serving result is inferred.", "",
         "|Metric|Ratio|", "|---|---:|"]
for metric, value in seven.items():
    lines.append(f"|{metric}|{value:.3f}×|" if value is not None else f"|{metric}|N/A|")
lines += ["", "|Case|Accepted reps|Port layer ms|AMX layer ms|Layer gain (range)|Port core ms|AMX core ms|Core gain (range)|",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
for name in NAMES:
    c=cases[name]; layer=c["metrics"]["layer_ms"];core=c["metrics"]["core_ms"]
    lines.append(f'|{name}|{c["accepted_reps"]}|{layer["baseline_median_ms"]:.3f}|{layer["candidate_median_ms"]:.3f}|{layer["paired_gm"]:.3f}× ({layer["gain_min"]:.3f}–{layer["gain_max"]:.3f})|{core["baseline_median_ms"]:.3f}|{core["candidate_median_ms"]:.3f}|{core["paired_gm"]:.3f}× ({core["gain_min"]:.3f}–{core["gain_max"]:.3f})|')
lines += ["", "Rejected A/A repetitions remain in the worker JSON files.", ""]
(REPORT / "SUMMARY.md").write_text("\n".join(lines))
print(json.dumps(dict(seven_metrics=seven, accepted={k:v["accepted_reps"] for k,v in cases.items()},
                      rejected={k:v["rejected_reps"] for k,v in cases.items()}), indent=2), flush=True)
