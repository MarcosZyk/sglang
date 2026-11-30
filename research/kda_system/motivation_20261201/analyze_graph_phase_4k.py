"""Observer-only phase summary for current V7 and vector-norm AMX cores."""
from pathlib import Path
import hashlib
import json
import statistics

HERE = Path(__file__).resolve().parent
paths = sorted((HERE / "evidence").glob("graph_phase_4k_rep*.json"))
assert len(paths) == 3
rows = [json.loads(path.read_text()) for path in paths]
assert {row["rep"] for row in rows} == {0, 1, 2}
assert len({row["source_sha256"] for row in rows}) == 1
assert len({row["trace_sha256"] for row in rows}) == 1
assert len({json.dumps(row["binaries_sha256"], sort_keys=True) for row in rows}) == 1
assert hashlib.sha256((HERE / "profile_graph_4k.py").read_bytes()).hexdigest() == rows[0]["source_sha256"]
for row in rows:
    assert row["complete"] and len(row["windows"]) == 7
    assert row["pool_after"]["misses"] == row["pool_before"]["misses"]
    assert all(item["normal_profile_output_bitwise"] and
               item["normal_profile_state_bitwise"] and
               item["output_nrms_vs_gpu"] < 0.03 and
               item["state_nrms_vs_gpu"] < 0.03
               for item in row["validation"].values())
    for window in row["windows"]:
        assert set(window["arms"]) == {"gpu", "amx_c64", "amx_c32"}
        for arm in ("amx_c64", "amx_c32"):
            assert window["arms"][arm]["active_workers"] == 32
            assert window["arms"][arm]["total_head_chunks"] == (
                4096 // (64 if arm.endswith("c64") else 32) * 32
            )

def med(xs):
    return statistics.median(xs)

summary = {"binaries_sha256": rows[0]["binaries_sha256"],
           "trace_sha256": rows[0]["trace_sha256"],
           "replications": [], "stages": {}}
for row in rows:
    summary["replications"].append({
        "rep": row["rep"],
        "envelope_median_ms": {
            arm: med(w["arms"][arm]["envelope_ms"] for w in row["windows"])
            for arm in ("gpu", "amx_c64", "amx_c32")
        }
    })
print("Per-process median observer envelopes (ms)")
for rep in summary["replications"]:
    print(rep["rep"], *(round(rep["envelope_median_ms"][arm], 3)
                        for arm in ("gpu", "amx_c64", "amx_c32")))
windows = [window for row in rows for window in row["windows"]]
for arm in ("gpu", "amx_c64", "amx_c32"):
    names = rows[0]["gpu_phases"] if arm == "gpu" else rows[0]["amx_phases"]
    bucket = {}
    for name in names:
        values = [
            window["arms"][arm]["phases_ms"][name] if arm == "gpu" else
            window["arms"][arm]["critical_worker"]["phases_ms"][name]
            for window in windows
        ]
        shares = [
            100 * value / window["arms"][arm]["envelope_ms"]
            for value, window in zip(values, windows)
        ]
        bucket[name] = {"median_ms": med(values), "median_envelope_pct": med(shares)}
    summary["stages"][arm] = bucket
    print("\n", arm, "phase medians (ms, envelope %)")
    for name, result in bucket.items():
        print(name, round(result["median_ms"], 3),
              round(result["median_envelope_pct"], 1))
    env = [window["arms"][arm]["envelope_ms"] for window in windows]
    print("envelope", round(med(env), 3))
    if arm != "gpu":
        outside = [
            window["arms"][arm]["envelope_ms"] -
            (window["arms"][arm]["critical_worker"]["start_delay_ms"] +
             window["arms"][arm]["critical_worker"]["wall_ms"])
            for window in windows
        ]
        print("outside-critical-worker", round(med(outside), 3))
out = HERE / "evidence" / "summary_graph_phase_4k.json"
out.write_text(json.dumps(summary, indent=2) + "\n")
print("\nSaved", out)
