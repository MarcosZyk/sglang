"""Summarize the fixed A1/B/A2 A3B prefill MoE workspace experiment."""
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

DEST = Path(sys.argv[1])
status = json.loads((DEST / "status.json").read_text())
assert status["complete"]
ORDER = status["order"]
assert ORDER == ["A1", "B", "A2"]
METRICS = (
    ("prefill-kernel", lambda row, trace: trace["operator_phase_ms"]["recurrence"]),
    ("prefill-KDA-layer", lambda row, trace: trace["layer_ns"]["total"] / 1e6),
    ("e2e-prefill", lambda row, trace: row["ttft_ms"]),
    ("e2e-total", lambda row, trace: row["e2e_ms"]),
    ("routed-MoE-op", lambda row, trace: trace["moe_workspace"]["op_wall_ms"]),
    ("MoE-forward", lambda row, trace: trace["layer_ns"]["moe"] / 1e6),
    ("routed-experts-module", lambda row, trace: trace["moe_ns"]["routed_experts"] / 1e6),
    ("full-model-forward", lambda row, trace: trace["model_wall_ns"] / 1e6),
)
records = defaultdict(dict)
raw = []
for run in status["runs"]:
    assert run["complete"] and run["outputs_equal"]
    load = run["load"]
    traces = [
        json.loads(s) for s in (DEST / f"load_{load}" / "layer_trace.jsonl").read_text().splitlines()
        if s.strip()
    ]
    for trace in traces:
        control = trace["control"]
        if control["phase"] != "measurement":
            continue
        key = (load, control["rep"], control["variant"])
        assert key not in records
        records[key]["trace"] = trace
    for row in run["rows"]:
        key = (load, row["rep"], row["variant"])
        assert "trace" in records[key]
        records[key]["row"] = row
        raw.append(dict(load=load, rep=row["rep"], variant=row["variant"],
                        output_ids=row["output_ids"],
                        metrics={name: fn(row, records[key]["trace"]) for name, fn in METRICS}))
assert len(raw) == status["loads"] * status["repetitions"] * len(ORDER)
summary = dict(
    case_id=status["case_id"], input_tokens=status["input_tokens"],
    output_tokens=status["output_tokens"], layer_id=status["layer_id"],
    loads=status["loads"], repetitions=status["repetitions"],
    metrics={}, raw=raw,
)
for name, fn in METRICS:
    processes = []
    for load in range(status["loads"]):
        baseline_pairs, candidates, a1s, a2s = [], [], [], []
        for rep in range(status["repetitions"]):
            a1 = records[(load, rep, "A1")]
            b = records[(load, rep, "B")]
            a2 = records[(load, rep, "A2")]
            v1 = fn(a1["row"], a1["trace"])
            vb = fn(b["row"], b["trace"])
            v2 = fn(a2["row"], a2["trace"])
            assert min(v1, vb, v2) > 0
            baseline_pairs.append((v1 + v2) / 2)
            candidates.append(vb)
            a1s.append(v1)
            a2s.append(v2)
        base = statistics.mean(baseline_pairs)
        cand = statistics.mean(candidates)
        processes.append(dict(load=load, baseline_ms=base, candidate_ms=cand,
                              paired_speedup=base / cand,
                              aa_ratio=statistics.mean(a1s) / statistics.mean(a2s)))
    summary["metrics"][name] = dict(
        baseline_ms=statistics.median(p["baseline_ms"] for p in processes),
        candidate_ms=statistics.median(p["candidate_ms"] for p in processes),
        paired_speedup=statistics.geometric_mean(p["paired_speedup"] for p in processes),
        process_speedup_range=[
            min(p["paired_speedup"] for p in processes),
            max(p["paired_speedup"] for p in processes),
        ],
        aa_ratio_range=[
            min(p["aa_ratio"] for p in processes),
            max(p["aa_ratio"] for p in processes),
        ],
        processes=processes,
    )
(DEST / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps({
    name: {key: value for key, value in info.items() if key != "processes"}
    for name, info in summary["metrics"].items()
}, indent=2), flush=True)
