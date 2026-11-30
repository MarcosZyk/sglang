"""Summarize the observer-only 2x4K recurrent-core phase trace."""
import json
import statistics as st
import sys
from pathlib import Path

path = Path(sys.argv[1])
runs = [json.loads(p.read_text()) for p in sorted(path.glob("core_phase_rep*.json"))]
assert len(runs) == 3
for run in runs:
    assert run["complete"] and len(run["samples"]) == 7
    assert all(all(check.values()) for check in run["validation"].values())
    assert run["pool_after"]["misses"] == 0
assert len({run["normal_core_source_sha256"] for run in runs}) == 1
assert len({run["profile_core_source_sha256"] for run in runs}) == 1
assert len({json.dumps(run["binaries_sha256"], sort_keys=True) for run in runs}) == 1

windows = [sample for run in runs for sample in run["samples"]]
def med(values):
    return st.median(values)
def show(name, values):
    print(f"{name:<38} {med(values):8.3f} ms (min {min(values):.3f}, max {max(values):.3f})")
def vals(arm, expression):
    return [expression(sample["arms"][arm]["calls"]) for sample in windows]
def calls(arm, forward):
    return [sample["arms"][arm]["calls"][forward] for sample in windows]

print("Complete runs:", [run["rep"] for run in runs], "; paired windows:", len(windows))
print("Profile/normal output and state bitwise:", all(all(all(c.values()) for c in run["validation"].values()) for run in runs))
print("Pool misses:", sum(run["pool_after"]["misses"] for run in runs))
print()
for arm in ("v6", "amx"):
    print(arm.upper(), "2x4K core")
    envelopes = vals(arm, lambda cs: sum(c["envelope_ms"] for c in cs))
    show("operator envelope", envelopes)
    for f in (0, 1):
        show(f"call {f+1} envelope", [c["envelope_ms"] for c in calls(arm, f)])
    phase_names = runs[0]["v6_phase_names"] if arm == "v6" else runs[0]["phase_names"]
    for phase in phase_names:
        totals = vals(arm, lambda cs: sum(c["phases_ms"][phase] if arm == "v6" else c["critical_worker"]["phases_ms"][phase] for c in cs))
        shares = [100 * value / envelope for value, envelope in zip(totals, envelopes)]
        print(f"  {phase:<36} {med(totals):8.3f} ms {med(shares):6.2f}%")
    attributed = vals(arm, lambda cs: sum(sum(c["phases_ms"].values()) if arm == "v6" else sum(c["critical_worker"]["phases_ms"].values()) for c in cs))
    show("sum of phases", attributed)
    show("envelope minus sum of phases", [e-a for e,a in zip(envelopes, attributed)])
    if arm == "amx":
        for name, getter in (
            ("critical worker wall", lambda c: c["critical_worker"]["wall_ms"]),
            ("critical worker CPU", lambda c: c["critical_worker"]["cpu_ms"]),
            ("critical worker start delay", lambda c: c["critical_worker"]["start_delay_ms"]),
            ("worker unattributed", lambda c: c["critical_worker"]["unattributed_worker_ms"]),
            ("outside critical worker", lambda c: c["envelope_outside_critical_worker_ms"]),
        ):
            show(name, vals(arm, lambda cs: sum(getter(c) for c in cs)))
        print("active workers:", sorted({c["active_workers"] for sample in windows for c in sample["arms"][arm]["calls"]}))
        print("chunk tasks:", sorted({c["total_chunk_tasks"] for sample in windows for c in sample["arms"][arm]["calls"]}))
    print()
print("Per-process 2x4K envelope medians")
for run in runs:
    for arm in ("v6", "amx"):
        arr=[sum(c["envelope_ms"] for c in sample["arms"][arm]["calls"]) for sample in run["samples"]]
        print(run["rep"], arm, f"{med(arr):.3f}", "ms")
