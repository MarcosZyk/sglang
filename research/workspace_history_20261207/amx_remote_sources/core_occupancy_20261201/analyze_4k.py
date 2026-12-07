"""Summarize measured CPU-core occupancy for A3B 4K recurrent cores."""
from pathlib import Path
import gzip
import json
import statistics

HERE = Path(__file__).resolve().parent
FILES = sorted((HERE / "evidence").glob("occupancy_4k_rep*.json.gz"))
assert len(FILES) == 3, FILES

def load_record(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)

records = [load_record(path) for path in FILES]
assert all(record["complete"] for record in records)
assert len({record["trace_sha256"] for record in records}) == 1
assert len({json.dumps(record["binaries_sha256"], sort_keys=True) for record in records}) == 1

def median(values):
    return statistics.median(values)

summary = {
    "scope": "A3B layer-0 recurrent core, one 4096-token call, 64 bound logical CPUs",
    "definition": "effective_busy_cores = process CPU time / wall time",
    "rows": [],
}
for record in records:
    for arm in ("baseline", "redesign"):
        samples = [
            sample
            for window in record["windows"]
            for sample in window["samples"].values()
            if sample["arm"] == arm
        ]
        assert len(samples) == 24
        top32 = []
        wait_sums = []
        slice_medians = []
        for sample in samples:
            pinned = sorted(
                (row for row in sample["thread_rows"] if row["allowed"].isdigit()),
                key=lambda row: row["cpu_ms"],
                reverse=True,
            )
            top32.append(sum(row["cpu_ms"] for row in pinned[:32]) /
                         sum(row["cpu_ms"] for row in pinned))
            wait_sums.append(sum(row["runqueue_wait_ms"] for row in pinned))
            active = [row for row in pinned if row["cpu_ms"] >= 0.1]
            slice_medians.append(median(row["slices"] for row in active))
        same_arm_aa = []
        for window in record["windows"]:
            a = window["samples"][arm + "_A"]["wall_ms"]
            b = window["samples"][arm + "_B"]["wall_ms"]
            same_arm_aa.append(abs(a - b) / ((a + b) / 2) * 100)
        summary["rows"].append({
            "rep": record["rep"],
            "arm": arm,
            "samples": len(samples),
            "median_wall_ms": median(s["wall_ms"] for s in samples),
            "median_process_cpu_ms": median(s["process_cpu_ms"] for s in samples),
            "median_effective_busy_cores": median(s["effective_busy_cores"] for s in samples),
            "effective_busy_cores_range": [
                min(s["effective_busy_cores"] for s in samples),
                max(s["effective_busy_cores"] for s in samples),
            ],
            "median_active_pinned_workers_0p1ms": median(
                s["active_pinned_workers_0p1ms"] for s in samples
            ),
            "minimum_active_pinned_workers_0p1ms": min(
                s["active_pinned_workers_0p1ms"] for s in samples
            ),
            "median_top32_thread_cpu_fraction": median(top32),
            "median_pinned_runqueue_wait_sum_ms": median(wait_sums),
            "max_pinned_runqueue_wait_sum_ms": max(wait_sums),
            "median_thread_timeslices": median(slice_medians),
            "aa_wall_max_percent": max(same_arm_aa),
        })
dest = HERE / "evidence/summary_4k.json"
dest.write_text(json.dumps(summary, indent=2) + "\n")
for row in summary["rows"]:
    print(
        "rep", row["rep"], row["arm"],
        "wall_ms", round(row["median_wall_ms"], 3),
        "process_cpu_ms", round(row["median_process_cpu_ms"], 3),
        "effective_busy_cores", round(row["median_effective_busy_cores"], 2),
        "active_pinned", row["median_active_pinned_workers_0p1ms"],
        "top32_cpu_fraction", round(row["median_top32_thread_cpu_fraction"], 4),
        "aa_max_percent", round(row["aa_wall_max_percent"], 2),
    )
