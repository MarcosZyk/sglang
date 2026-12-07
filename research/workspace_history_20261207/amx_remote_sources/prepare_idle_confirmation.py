"""Freeze the selected two-process confirmation; preparation only, no benchmark."""
from pathlib import Path
import ast
import datetime
import hashlib
import json
import os

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
OUT = ROOT / "reports/kda_system/flow_exploration_20261110"
dest = OUT / "idle_confirmation_plan.json"
assert not dest.exists(), "Never overwrite a frozen confirmation plan"
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
pilot_path = OUT / "idle_conditioning_r0.json"
summary_path = OUT / "idle_conditioning_summary_r0.json"
pilot = json.loads(pilot_path.read_text())
summary = json.loads(summary_path.read_text())
assert pilot["complete"] and summary["worker_complete"]
assert pilot["plan"]["worker_sha256"] == sha(ROOT / "research/kda_system/flow_idle_conditioning_worker.py")
assert pilot["plan"]["worker_sha256"] == "6907072b2097e71690709ab79c5466e61770c5be56a01c9a5e57a62a90d23a77"
assert summary["source_sha256"] == sha(pilot_path)
binding = pilot["plan"]["model_launch_binding"]
assert binding["gomp_proc_bind"] == 0 and binding["actual_omp_logical_worker_cpu_order"] == sorted(binding["requested_pool_places_order"])
for name in ["flow_idle_confirmation_worker.py", "analyze_flow_idle_confirmation.py"]:
    p = ROOT / "research/kda_system" / name
    ast.parse(p.read_text(), filename=str(p))
selection = {
    "basis": (
        "Prior completed model-matched pilot: select only B4/pool16 and32-task/private16 marker; "
        "zero versus20ms before the same4MiB ATen add. Preserve geometry/math/placement; "
        "no fresh confirmation results used for selection."
    ),
    "pilot_path": str(pilot_path.relative_to(ROOT)),
    "pilot_sha256": sha(pilot_path),
    "pilot_summary_path": str(summary_path.relative_to(ROOT)),
    "pilot_summary_sha256": sha(summary_path),
    "conditions": ["no_delay", "idle20ms_before_add"],
    "kda": {"B": 4, "H": 32, "D": 128, "layers": 20, "workers": 16},
    "marker": {"tasks": 32, "bytes_per_task": 64, "private_workers": 16, "reference_workers": 64},
    "pilot_selected_observations": [],
}
for row in summary["rows"]:
    if row["condition"]["name"] != "idle20ms_before_add":
        continue
    if row["kind"] == "complete_KDA" and row["geometry"]["B"] == 4:
        item = row["arms"]["pool16"]
        assert item["slower_than_both_in_every_window"]
        selection["pilot_selected_observations"].append({
            "kind": "complete_KDA", "B": 4,
            "paired_window_ratio_GM": item["matched_window_ratio_GM"],
            "window_ratios": [p["ratio"] for p in item["window_pairs"]],
        })
    if row["kind"] == "bare_marker":
        item = row["arms"]["private_pool16"]
        selection["pilot_selected_observations"].append({
            "kind": "bare_marker", "paired_window_ratio_GM": item["matched_window_ratio_GM"],
            "private_registry_is_separate": True,
        })
files = [
    pilot_path, summary_path, OUT / "idle_conditioning_plan_r0.json",
    ROOT / "research/kda_system/flow_idle_conditioning_worker.py",
    ROOT / "research/kda_system/flow_idle_confirmation_worker.py",
    ROOT / "research/kda_system/analyze_flow_idle_confirmation.py",
    Path(__file__),
    OUT / "IDLE_CONFIRMATION_PROTOCOL.md",
    OUT / "final_plan.json",
]
files.extend(ROOT / name for name in pilot["plan"]["hashes"])
hashes = {str(p.relative_to(ROOT)): sha(p) for p in files}
for rel, expected in pilot["plan"]["hashes"].items():
    assert hashes[rel] == expected, ("Measured pilot dependency changed", rel)
absolute_hashes = binding["sg_loading_dependencies_sha256"]
for name, expected in absolute_hashes.items():
    assert sha(Path(name)) == expected, ("SG loading path changed", name)
plan = {
    "frozen_before_confirmation": True,
    "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "fresh_reps": [1, 2],
    "fresh_processes": 2,
    "calls_per_window": 20,
    "windows": 2,
    "timed_calls_per_process": 480,
    "timed_calls_total": 960,
    "selection": selection,
    "model_binding": binding,
    "unused_pool8_cold_setup_retained": True,
    "wrapper": "Root holds shared pipeline flock and pauses/restores services for serialized fresh subprocesses",
    "statistics": "Within-process per-window arithmetic A/A midpoint/candidate; GM windows then equal-weight GM fresh processes",
    "hashes": hashes,
    "absolute_dependency_hashes": absolute_hashes,
    "scope": "Fresh operator/marker mechanism confirmation; no model inference, no hardware-root-cause or E2E claim",
}
dest.write_text(json.dumps(plan, indent=2) + "\n")
print("IDLE CONFIRMATION PLAN FROZEN", str(dest), sha(dest))
