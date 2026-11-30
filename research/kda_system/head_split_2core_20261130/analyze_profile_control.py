"""Analyze paired observer-only A3B 4K head-split profile JSON."""
import gzip
import json
import statistics as st
import sys
from pathlib import Path

path = Path(sys.argv[1])
files = sorted(path.glob("phase_rep*.json")) or sorted(path.glob("phase_rep*.json.gz"))
runs = [json.loads(gzip.open(p, "rt").read() if p.suffix == ".gz" else p.read_text()) for p in files]
assert len(runs) == 3
assert all(r["complete"] and len(r["windows"]) == 10 for r in runs)
assert all(all(v["bitwise"] for x in r["validation"].values() for v in x.values())
           for r in runs)
assert len({json.dumps(r["binaries_sha256"], sort_keys=True) for r in runs}) == 1
groups = {
    "scratch": {"base": ("scratch_construct", "scratch_clear"),
                "split": ("scratch_construct",)},
    "qk_norm_gate": {"base": ("qk_norm_gate",), "split": ("qk_norm_gate",)},
    "incoming_operand": {"base": ("incoming_operand",), "split": ("incoming_operand",)},
    "coefficients": {"base": ("coefficients",), "split": ("coefficients_and_bf16",)},
    "weighted_key": {"base": ("weighted_key",), "split": ("weighted_key",)},
    "state_pack": {"base": ("state_pack",), "split": ("state_pack",)},
    "incoming_gemm": {"base": ("incoming_gemm",), "split": ("incoming_gemm",)},
    "triangular_solve": {"base": ("triangular_solve",), "split": ("triangular_solve",)},
    "readout_delta_pack_gemm": {"base": ("readout_delta_pack_gemm",),
                                "split": ("readout_delta_pack_gemm",)},
    "output_store": {"base": ("output_store",), "split": ("output_store",)},
    "delta_pack": {"base": ("delta_pack",), "split": ("delta_pack",)},
    "state_decay": {"base": ("state_decay",), "split": ("state_decay",)},
    "outgoing_gemm": {"base": ("outgoing_gemm",), "split": ("outgoing_gemm",)},
}
for mapping in groups.values():
    mapping["control"] = mapping["split"]
shared = ("qk_norm_gate", "incoming_operand", "coefficients", "weighted_key")
value = tuple(x for x in groups if x not in (*shared, "scratch"))
def med(x):
    return st.median(x)
def crit(call):
    return max(call["workers"], key=lambda w: w["start_delay_ms"] + w["wall_ms"])
def phase(worker, arm, category):
    return sum(worker["phases_ms"][x] for x in groups[category][arm])
def category_crit(call, category):
    return phase(crit(call), call["arm"], category)
def category_all(call, category):
    return sum(phase(w, call["arm"], category) for w in call["workers"])
def pair_value(window, arm, fn):
    vals = [fn(c) for c in window["calls"] if c["arm"] == arm]
    assert len(vals) == (2 if arm == "control" else 1)
    return st.mean(vals)
windows = [w for r in runs for w in r["windows"]]
print("complete runs", [r["rep"] for r in runs], "paired windows", len(windows))
print("validation bitwise", True)
for label, fn in (
    ("envelope_ms", lambda c:c["envelope_ms"]),
    ("process_cpu_ms", lambda c:c["process_cpu_ms"]),
    ("worker_thread_cpu_sum_ms", lambda c:c["worker_thread_cpu_sum_ms"]),
    ("worker_phase_sum_ms", lambda c:c["worker_phase_sum_ms"]),
    ("critical_worker_wall_ms", lambda c:crit(c)["wall_ms"]),
    ("critical_worker_start_delay_ms", lambda c:crit(c)["start_delay_ms"]),
    ("critical_worker_cpu_ms", lambda c:crit(c)["thread_cpu_ms"]),
    ("critical_worker_phase_sum_ms", lambda c:sum(crit(c)["phases_ms"].values())),
    ("active_cpu_ids", lambda c:len(c["active_cpus"])),
    ("minor_faults", lambda c:c["minor_faults"]),
    ("worker_voluntary_switches", lambda c:sum(w["voluntary_switches"] for w in c["workers"])),
    ("worker_involuntary_switches", lambda c:sum(w["involuntary_switches"] for w in c["workers"])),
):
    print(label, *(f"{arm}={med([pair_value(w,arm,fn) for w in windows]):.3f}" for arm in ("control","split")))
aa = [abs(c[0]["envelope_ms"]-c[1]["envelope_ms"])/st.mean([c[0]["envelope_ms"],c[1]["envelope_ms"]])*100
      for w in windows for c in [[x for x in w["calls"] if x["arm"]=="control"]]]
print("AA envelope median/max_pct", med(aa), max(aa), "windows_le_5pct", sum(x<=5 for x in aa), "/", len(aa))
ratios = [pair_value(w,"control",lambda c:c["envelope_ms"])/pair_value(w,"split",lambda c:c["envelope_ms"]) for w in windows]
print("profile paired speedup median", med(ratios), "range", min(ratios), max(ratios))
print("Categories: critical worker ms / all-worker phase ms")
for category in groups:
    a = med([pair_value(w,"control",lambda c:category_crit(c,category)) for w in windows])
    b = med([pair_value(w,"split",lambda c:category_crit(c,category)) for w in windows])
    ac = med([pair_value(w,"control",lambda c:category_all(c,category)) for w in windows])
    bc = med([pair_value(w,"split",lambda c:category_all(c,category)) for w in windows])
    print(f"{category:<27} {a:7.3f} {b:7.3f} | {ac:8.2f} {bc:8.2f} x{bc/ac:5.2f}")
for name, names in (("shared",shared), ("value",value), ("all",tuple(groups))):
    a = med([pair_value(w,"control",lambda c:sum(category_crit(c,n) for n in names)) for w in windows])
    b = med([pair_value(w,"split",lambda c:sum(category_crit(c,n) for n in names)) for w in windows])
    ac = med([pair_value(w,"control",lambda c:sum(category_all(c,n) for n in names)) for w in windows])
    bc = med([pair_value(w,"split",lambda c:sum(category_all(c,n) for n in names)) for w in windows])
    print(f"{name:<27} {a:7.3f} {b:7.3f} | {ac:8.2f} {bc:8.2f} x{bc/ac:5.2f}")
print("per-run envelope/process CPU medians")
for r in runs:
    for arm in ("control","split"):
        print(r["rep"], arm, "envelope", med([pair_value(w,arm,lambda c:c["envelope_ms"]) for w in r["windows"]]),
              "cpu", med([pair_value(w,arm,lambda c:c["process_cpu_ms"]) for w in r["windows"]]))
