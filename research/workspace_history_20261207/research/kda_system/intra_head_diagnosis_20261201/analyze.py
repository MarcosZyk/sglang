"""Aggregate Docker replay controls and fixed-arm serving evidence."""
from pathlib import Path
import argparse
import json
import math
import statistics

assert Path("/.dockerenv").exists()
parser = argparse.ArgumentParser()
parser.add_argument("--partial", action="store_true")
args = parser.parse_args()
ROOT = Path("/workspace")
OUT = ROOT / "reports/kda_system/intra_head_diagnosis_20261201"
median = statistics.median
gm = lambda xs: math.exp(statistics.mean(math.log(x) for x in xs))
replays = [json.loads(path.read_text()) for path in sorted(OUT.glob("replay_seed*.json"))]
assert len(replays) == 3 and all(r["complete"] for r in replays)
profiles = [r for f in replays for r in f["profiles"]]
result = {
    "complete": False, "scope": "diagnosis, not a certified performance claim",
    "replay": {}, "replay_profiles": {}, "serving": {}, "serving_profiles": {},
    "validation_count": sum(len(r["validations"]) for r in replays),
    "cpus": replays[0]["cpus"], "build_receipt": replays[0]["build_receipt"],
}
for condition in ("warm", "idle20"):
    result["replay"][condition] = {}
    result["replay_profiles"][condition] = {}
    for arm in replays[0]["configs"]:
        summaries = [r["summary"][condition][arm] for r in replays]
        ratios = [x["paired_speedup_median"] for x in summaries]
        result["replay"][condition][arm] = {
            "median_ms": median(x["wall_ms"] for x in summaries),
            "process_medians_ms": [x["wall_ms"] for x in summaries],
            "paired_speedup_gm": gm(ratios), "paired_process_ratios": ratios,
            "aa_max_pct": 100*max(x["aa_max"] for x in summaries),
            "n_per_process": summaries[0]["n"],
        }
    for arm in ("O1", "O8", "A1", "A8", "T8"):
        rows = [r for r in profiles if r["condition"] == condition and r["arm"] == arm]
        keys = ("wall_ms", "prep_sum_ms", "consume_sum_ms", "wait_sum_ms", "loop_max_ms",
                "launch_tail_ms", "wall_minus_cpu_max_ms")
        aggregate = {key: median(r[key] for r in rows) for key in keys}
        for key, col in (("prep_cpu_sum_ms", 10), ("consume_cpu_sum_ms", 11), ("wait_cpu_sum_ms", 12)):
            aggregate[key] = median(sum(w[col] for w in r["workers"]) for r in rows)
        aggregate["critical"] = {key: median(r["critical"][key] for r in rows) for key in
                                ("prep_ms", "consume_ms", "wait_ms", "loop_ms", "thread_cpu_ms")}
        aggregate["n_calls"] = len(rows)
        result["replay_profiles"][condition][arm] = aggregate

KEYS = (
    "prefill_kernel_ms", "prefill_layer_ms", "e2e_prefill_ms", "decode_kernel_ms",
    "decode_layer_ms", "e2e_decode_ms", "e2e_total_ms",
)
ARMS = ("head_value_only", "head_private_window", "head_team")
found = {}
observers = {}
outputs = []
for path in sorted((OUT / "serving").glob("*/status.json")):
    status = json.loads(path.read_text())
    if not status.get("complete"):
        continue
    key = (status["fixed_variant"], status["seed"])
    if status["measurement_kind"] == "observer":
        observers[key] = (status, path)
        continue
    assert key not in found, key
    assert len(status["rows"]) == 6 and status["output_parity"]
    assert all(v["prefill_tokens"] == [4096, 4096] and v["decode_calls"] == 31
               for v in status["coverage"].values())
    found[key] = (status, path)
    outputs.extend(tuple(x["output_ids"]) for x in status["rows"])
expected = {(arm, seed) for arm in ARMS for seed in (0, 1)}
if not args.partial:
    assert set(found) == expected, set(found)
    assert set(observers) == {(arm, 2) for arm in ARMS}, set(observers)
    assert len(set(outputs)) == 1
    assert len({status["graph_receipt"]["binary_sha256"] for status, _ in found.values()}) == 1
    assert len({status["model_revision"] for status, _ in found.values()}) == 1

processes = {}
for (arm, seed), (status, path) in found.items():
    rows = status["rows"]
    medians = {name: median(r["metrics"][name] for r in rows) for name in KEYS}
    aa = {name: max(abs(rows[i]["metrics"][name]-rows[i+1]["metrics"][name]) /
                    ((rows[i]["metrics"][name]+rows[i+1]["metrics"][name])/2)
                    for i in (0, 2, 4)) for name in KEYS}
    processes.setdefault(arm, []).append({
        "seed": seed, "medians": medians, "aa": aa, "status": str(path),
        "graph_sha256": status["graph_receipt"]["binary_sha256"],
    })
for arm, entries in processes.items():
    result["serving"][arm] = {
        name: {"median_ms": median(e["medians"][name] for e in entries),
               "per_process_medians_ms": [e["medians"][name] for e in entries],
               "aa_max_pct": 100*max(e["aa"][name] for e in entries)}
        for name in KEYS
    }
result["serving_processes"] = processes
result["serving_ratios"] = {}
for numerator, denominator in ((ARMS[0], ARMS[1]), (ARMS[0], ARMS[2]), (ARMS[1], ARMS[2])):
    entries = []
    for seed in (0, 1):
        if (numerator, seed) not in found or (denominator, seed) not in found:
            continue
        a = found[(numerator, seed)][0]["rows"]
        b = found[(denominator, seed)][0]["rows"]
        entries.append({name: median(r["metrics"][name] for r in a) /
                       median(r["metrics"][name] for r in b) for name in KEYS})
    if entries:
        result["serving_ratios"][numerator+"_to_"+denominator] = {
            name: {"gm": gm(e[name] for e in entries), "per_seed": [e[name] for e in entries]}
            for name in KEYS
        }

for (arm, seed), (status, path) in observers.items():
    assert len(status["rows"]) == 2 and status["output_parity"]
    traces = [json.loads(x) for x in (path.parent / "layer_trace.jsonl").read_text().splitlines()]
    trace = [x for x in traces if x["phase"] == "main" and x["mode"] == "EXTEND"]
    rows = []
    for t in trace:
        assert len(t["worker_profiles"]) == 1
        workers = t["worker_profiles"][0]
        assert sorted(int(w[0]) for w in workers) == sorted(result["cpus"])
        assert all(w[8] == 1 and w[14] == 128 and w[13] == (64 if arm=="head_team" else 128)
                   for w in workers)
        critical = max(workers, key=lambda w: w[7])
        partner = next(w for w in workers if w[2] == critical[2] and w[3] != critical[3])
        row = {"core_ms": t["operator_phase_ms"]["recurrence"],
               "critical_prep_ms": critical[4], "critical_consume_ms": critical[5],
               "critical_wait_ms": critical[6], "critical_loop_ms": critical[7],
               "critical_cpu_ms": critical[9], "critical_rank": critical[3],
               "partner_prep_ms": partner[4], "partner_consume_ms": partner[5],
               "partner_wait_ms": partner[6],
               "worker_wall_minus_cpu_max_ms": max(w[7]-w[9] for w in workers)}
        for name, col in (("prep_sum_ms", 4), ("consume_sum_ms", 5), ("wait_sum_ms", 6),
                          ("prep_cpu_sum_ms", 10), ("consume_cpu_sum_ms", 11), ("wait_cpu_sum_ms", 12)):
            row[name] = sum(w[col] for w in workers)
        row["launch_tail_ms"] = row["core_ms"]-critical[7]
        rows.append(row)
    assert len(rows) == 4
    result["serving_profiles"][arm] = {
        "medians": {name: median(r[name] for r in rows) for name in rows[0]},
        "calls": rows, "n_calls": len(rows), "status": str(path),
    }
    outputs.extend(tuple(r["output_ids"]) for r in status["rows"])

result["all_output_ids_equal"] = len(set(outputs)) == 1 if outputs else None
result["complete"] = set(found) == expected and len(observers) == 3
if not args.partial:
    assert result["complete"] and result["all_output_ids_equal"]
    (OUT / "summary.json").write_text(json.dumps(result, indent=2)+"\n")
print("DIAG_ANALYSIS", json.dumps({
    "complete": result["complete"], "validation_count": result["validation_count"],
    "replay": result["replay"], "serving": result["serving"],
    "serving_ratios": result["serving_ratios"],
    "serving_profiles": {a: x["medians"] for a, x in result["serving_profiles"].items()},
    "all_output_ids_equal": result["all_output_ids_equal"],
}), flush=True)
