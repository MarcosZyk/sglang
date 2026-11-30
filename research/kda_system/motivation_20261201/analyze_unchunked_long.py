"""Summarize unchunked A3B serving A/B/A by input length and metric."""
from pathlib import Path
import json
import statistics
import sys

report = Path(sys.argv[1])
status = json.loads((report / "status.json").read_text())
assert status["complete"], status.get("error")
assert status["chunked_prefill_size"] == -1
assert status["max_prefill_tokens"] >= max(status["lengths"])
assert status["trace"]["measured_records"] == len(status["lengths"]) * 3 * status["repetitions"]
rows = [row for row in status["rows"] if row["phase"] == "measurement"]
traces = [json.loads(line) for line in (report / "layer_trace.jsonl").read_text().splitlines()
          if line.strip()]
traces = [row for row in traces if row["control"]["phase"] == "measurement"]
assert len(rows) == len(traces)
trace_by_key = {
    (row["control"]["length"], row["control"]["rep"], row["control"]["arm"]): row
    for row in traces
}
assert len(trace_by_key) == len(traces)

def metric(row, trace, name):
    if name == "prefill-kernel":
        return trace["operator_phase_ms"]["recurrence"]
    if name == "prefill-KDA-layer":
        return trace["layer_ns"]["total"] / 1e6
    if name == "e2e-prefill":
        return row["ttft_ms"]
    if name == "e2e-total":
        return row["elapsed_ms"]
    raise KeyError(name)

metrics = ("prefill-kernel", "prefill-KDA-layer", "e2e-prefill", "e2e-total")
indexed = {(r["length"], r["rep"], r["arm"]): r for r in rows}
assert len(indexed) == len(rows)
result = {
    "source": str(report),
    "command": status["command"],
    "chunked_prefill_size": status["chunked_prefill_size"],
    "max_prefill_tokens": status["max_prefill_tokens"],
    "outputs_equal_by_length": status["outputs_equal_by_length"],
    "lengths": {},
}
for length in status["lengths"]:
    entry = {
        "single_extend_verified": all(
            trace_by_key[(length, rep, arm)]["tokens"] == length and
            trace_by_key[(length, rep, arm)]["extend_prefix_lens_cpu"] == [0] and
            trace_by_key[(length, rep, arm)]["operator_calls"] == 1
            for rep in range(status["repetitions"]) for arm in range(3)
        ),
        "pool_miss_deltas": [
            trace_by_key[(length, rep, arm)]["pool_after"]["misses"] -
            trace_by_key[(length, rep, arm)]["pool_before"]["misses"]
            for rep in range(status["repetitions"]) for arm in range(3)
        ],
        "metrics": {},
    }
    for name in metrics:
        baseline, candidate, ratios, aa = [], [], [], []
        per_rep = []
        for rep in range(status["repetitions"]):
            b0 = metric(indexed[(length, rep, 0)],
                        trace_by_key[(length, rep, 0)], name)
            a = metric(indexed[(length, rep, 1)],
                       trace_by_key[(length, rep, 1)], name)
            b1 = metric(indexed[(length, rep, 2)],
                        trace_by_key[(length, rep, 2)], name)
            baseline.extend((b0, b1))
            candidate.append(a)
            ratios.append(((b0 + b1) / 2) / a)
            aa.append(max(b0, b1) / min(b0, b1) - 1)
            per_rep.append({"rep": rep, "baseline_before_ms": b0,
                            "amx_ms": a, "baseline_after_ms": b1,
                            "paired_speedup": ratios[-1],
                            "baseline_aa_pct": aa[-1] * 100})
        entry["metrics"][name] = {
            "baseline_median_ms": statistics.median(baseline),
            "amx_median_ms": statistics.median(candidate),
            "paired_speedup_median": statistics.median(ratios),
            "paired_speedup_min": min(ratios),
            "paired_speedup_max": max(ratios),
            "baseline_aa_max_pct": max(aa) * 100,
            "per_rep": per_rep,
        }
    result["lengths"][str(length)] = entry
out = report / "analysis.json"
out.write_text(json.dumps(result, indent=2) + "\n")
for length, entry in result["lengths"].items():
    print("LENGTH", length, "single_EXTEND", entry["single_extend_verified"],
          "pool_misses", entry["pool_miss_deltas"],
          "output_equal", result["outputs_equal_by_length"][length])
    for name in metrics:
        row = entry["metrics"][name]
        print(name, "baseline", round(row["baseline_median_ms"], 3),
              "amx", round(row["amx_median_ms"], 3),
              "paired x", round(row["paired_speedup_median"], 3),
              "range", round(row["paired_speedup_min"], 3),
              round(row["paired_speedup_max"], 3),
              "A/A max %", round(row["baseline_aa_max_pct"], 2))
print("Saved", out)
