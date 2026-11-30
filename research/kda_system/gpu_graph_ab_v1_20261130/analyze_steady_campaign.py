"""Combine independent A3B 8K A/B/A processes; preserve all A/A gates."""
from pathlib import Path
import json
import math
import statistics
import sys

root = Path(sys.argv[1])
folders = sorted(root.glob("a3b_8k_graph_ab_steady_*"))
assert len(folders) >= 2, folders
runs = []
for folder in folders:
    status = json.loads((folder / "status.json").read_text())
    assert status["complete"], (folder, status.get("error"))
    assert status["arm_warmups_per_measurement"] == 1
    summary = json.loads((folder / "paired_summary.json").read_text())
    assert summary["outputs_match"] and summary["output_ids"] == [288]
    runs.append((folder, status, summary))
for key in ("source_sha256", "binary_receipt", "conv_binary_receipt",
            "moe_binary_sha256", "pool_binary_sha256", "model_revision",
            "image_digest"):
    assert all(run[1][key] == runs[0][1][key] for run in runs), key

def gm(values):
    return math.exp(statistics.mean(math.log(x) for x in values))

metrics = ["prefill-kernel", "prefill-KDA-layer", "e2e-prefill",
           "decode-kernel", "decode-KDA-layer", "e2e-decode", "e2e-total"]
local = ["operator.short_conv", "operator.gate_beta", "operator.recurrence",
         "operator.gated_norm", "attention.input_projection",
         "attention.output_projection", "moe.routed_experts",
         "moe.shared_experts", "attention.operator_wall", "layer.total"]
def collect(name, category):
    entries = [run[2][category][name] for run in runs]
    return dict(
        baseline_median_ms=statistics.median(x["baseline_median_ms"] for x in entries),
        amx_median_ms=statistics.median(x["amx_median_ms"] for x in entries),
        independent_process_geometric_speedup=gm(
            x["paired_geometric_mean_speedup"] for x in entries),
        independent_process_speedups=[x["paired_geometric_mean_speedup"] for x in entries],
        aa_max_by_process_percent=[x["aa_max_percent"] for x in entries],
        aa_max_all_percent=max(x["aa_max_percent"] for x in entries),
        aa_pass_5_percent=all(x["aa_max_percent"] <= 5 for x in entries),
    )
table = {}
for name in metrics:
    table[name] = None if name.startswith("decode-") else collect(name, "seven_metrics")
diagnostic = {name: collect(name, "diagnostic") for name in local}
result = dict(
    input_tokens=8192, output_tokens=1, case="L_B1",
    prefill_forwards_per_request=2, prefill_forward_tokens=4096,
    measurement_repetitions_per_process=6,
    arm_warmups_per_measurement=1,
    independent_processes=len(runs),
    complete_runs=[str(x[0]) for x in runs],
    all_outputs_match=True,
    seven_metrics=table,
    diagnostic=diagnostic,
    valid_per_existing_5_percent_gate=all(
        value is None or value["aa_pass_5_percent"] for value in table.values()),
)
(root / "steady_campaign_summary.json").write_text(json.dumps(result, indent=2) + "\n")
print("processes", len(runs), "valid_5pct", result["valid_per_existing_5_percent_gate"])
for name in metrics:
    value = table[name]
    if value is None:
        print(name, "N/A")
    else:
        print(name, *(round(value[k], 4) for k in
              ("baseline_median_ms", "amx_median_ms",
               "independent_process_geometric_speedup", "aa_max_all_percent")))
