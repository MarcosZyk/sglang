"""Summarize 4K GPU-flow/AMX graph by chunk-size ablation."""
from pathlib import Path
import hashlib
import json
import statistics

HERE = Path(__file__).resolve().parent
ARMS = ("gpu_c64", "gpu_c32", "amx_c64", "amx_c32")
PAIRS = (
    ("same_c64_graph", "gpu_c64", "amx_c64"),
    ("same_c32_graph", "gpu_c32", "amx_c32"),
    ("gpu_chunk", "gpu_c64", "gpu_c32"),
    ("amx_chunk", "amx_c64", "amx_c32"),
    ("serving_arms", "gpu_c64", "amx_c32"),
)
rows = [
    json.loads(path.read_text())
    for path in sorted((HERE / "evidence").glob("chunk_graph_4k_rep*.json"))
]
assert len(rows) == 3
hashes = []
summary = []
for row in rows:
    assert row["complete"] and len(row["windows"]) == 12
    assert row["geometry"] == {
        "tokens": 4096, "requests": 1, "heads": 32,
        "dimension": 128, "worker_cores": 64,
    }
    assert row["pool_after"]["misses"] == row["pool_before"]["misses"]
    assert set(row["validation"]) == set(ARMS)
    for arm in ARMS:
        for component in ("output", "state"):
            check = row["validation"][arm][component]
            assert check["finite"] and check["nrms"] < 0.03
    hashes.append({
        "source": row["source_sha256"],
        "trace": row["trace_sha256"],
        **row["binaries_sha256"],
    })
    rep = {"rep": row["rep"], "arms": {}, "paired_ratios": {}}
    for arm in ARMS:
        samples = [
            sample for window in row["windows"]
            for sample in window["samples"][arm]
        ]
        assert len(samples) == 24
        rep["arms"][arm] = {
            metric: statistics.median(sample[metric] for sample in samples)
            for metric in ("wall_ms", "process_cpu_ms", "effective_busy_cores")
        }
        aa = [
            max(window["samples"][arm][0][metric],
                window["samples"][arm][1][metric]) /
            min(window["samples"][arm][0][metric],
                window["samples"][arm][1][metric]) - 1
            for window in row["windows"]
            for metric in ("wall_ms",)
        ]
        rep["arms"][arm]["aa_wall_max_pct"] = 100 * max(aa)
        rep["arms"][arm]["aa_wall_median_pct"] = 100 * statistics.median(aa)
    for label, numerator, denominator in PAIRS:
        rep["paired_ratios"][label] = {}
        for metric in ("wall_ms", "process_cpu_ms"):
            ratios = [
                statistics.median(
                    sample[metric] for sample in window["samples"][numerator]
                ) / statistics.median(
                    sample[metric] for sample in window["samples"][denominator]
                )
                for window in row["windows"]
            ]
            rep["paired_ratios"][label][metric] = {
                "median": statistics.median(ratios),
                "min": min(ratios),
                "max": max(ratios),
            }
    summary.append(rep)
assert len({json.dumps(h, sort_keys=True) for h in hashes}) == 1
source = HERE / "ablate_chunk_4k.py"
assert hashlib.sha256(source.read_bytes()).hexdigest() == hashes[0]["source"]
result = {
    "hashes": hashes[0],
    "replications": summary,
}
out = HERE / "evidence" / "summary_chunk_4k.json"
out.write_text(json.dumps(result, indent=2) + "\n")
for rep in summary:
    print("REP", rep["rep"])
    for arm in ARMS:
        x = rep["arms"][arm]
        print(
            arm, "wall", round(x["wall_ms"], 3),
            "cpu", round(x["process_cpu_ms"], 1),
            "busy", round(x["effective_busy_cores"], 1),
            "AA median/max %", round(x["aa_wall_median_pct"], 1),
            round(x["aa_wall_max_pct"], 1),
        )
    for label, *_ in PAIRS:
        vals = rep["paired_ratios"][label]
        print(
            label,
            "wall x", round(vals["wall_ms"]["median"], 3),
            "cpu x", round(vals["process_cpu_ms"]["median"], 3),
        )
print("Saved", out)
