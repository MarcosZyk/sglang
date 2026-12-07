"""Summarize worker phase clocks from fixed-arm serving diagnostics."""
from pathlib import Path
import json
import statistics

HERE = Path(__file__).resolve().parent
ROOT = HERE / "evidence_serving"
FIELDS = (
    "envelope_ms", "loop_max_ms", "critical_prep_ms", "critical_consume_ms",
    "critical_wait_ms", "wait_sum_ms", "prep_sum_ms", "consume_sum_ms",
)
arms = {"head_value_only": [], "head_team": []}
outputs = set()
hashes = set()
for path in sorted(ROOT.glob("*/status.json")):
    status = json.loads(path.read_text())
    assert status["complete"] and len(status["rows"]) == 2, path
    arm = status["fixed_variant"]
    outputs.add(tuple(status["rows"][0]["output_ids"]))
    hashes.add(status["graph_receipt"]["binary_sha256"])
    trace_path = path.parent / "layer_trace.jsonl"
    trace = [json.loads(line) for line in trace_path.read_text().splitlines() if line]
    selected = [row for row in trace if row["phase"] == "main" and row["mode"] == "EXTEND"]
    assert len(selected) == 4, (path, len(selected))
    for row in selected:
        assert row["tokens"] == 4096 and row["variant"] == arm
        profile = row["worker_profile"]
        workers = profile["worker_rows"]
        assert len(workers) == 64 and all(len(w) == 9 for w in workers)
        assert all(int(w[8]) == 1 for w in workers)
        critical = max(workers, key=lambda w: w[7])
        assert abs(critical[6] - profile["critical_wait_ms"]) < 1e-6
        team = int(critical[2])
        mate = next(w for w in workers if int(w[2]) == team and int(w[3]) != int(critical[3]))
        assert sum(int(w[2]) == team for w in workers) == 2
        item = {key: profile[key] for key in FIELDS}
        item.update({
            "process": path.parent.name,
            "arm": arm,
            "arm_label": row["arm"],
            "core_phase_ms": row["operator_phase_ms"]["recurrence"],
            "critical_cpu": int(critical[0]),
            "critical_team": team,
            "critical_rank": int(critical[3]),
            "mate_cpu": int(mate[0]),
            "mate_prep_ms": mate[4],
            "mate_consume_ms": mate[5],
            "mate_wait_ms": mate[6],
            "mate_loop_ms": mate[7],
            "cross_domain_teams": sum(
                1 for t in range(32)
                if len({int(w[1]) for w in workers if int(w[2]) == t}) > 1
            ),
        })
        arms[arm].append(item)
assert len(outputs) == 1 and len(hashes) == 1
assert all(len(items) == 8 for items in arms.values())
summary = {
    "graph_binary_sha256": next(iter(hashes)),
    "output_parity": True,
    "arms": {},
}
for arm, items in arms.items():
    summary["arms"][arm] = {
        "count": len(items),
        "median": {
            key: statistics.median(item[key] for item in items)
            for key in FIELDS + ("core_phase_ms",)
        },
        "range": {
            key: [min(item[key] for item in items), max(item[key] for item in items)]
            for key in FIELDS + ("core_phase_ms",)
        },
        "critical_ranks": [item["critical_rank"] for item in items],
        "critical_teams": [item["critical_team"] for item in items],
        "cross_domain_teams": [item["cross_domain_teams"] for item in items],
        "calls": items,
    }
(HERE / "serving_profile_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
)
for arm, data in summary["arms"].items():
    print(arm, data["median"])
    print("range wait critical", data["range"]["critical_wait_ms"])
    print("critical ranks", data["critical_ranks"])
    print("cross domain", data["cross_domain_teams"])
