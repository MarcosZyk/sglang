"""Summarize A3B layer clocks and percent shares over input lengths."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

assert Path("/.dockerenv").exists()
parser = argparse.ArgumentParser()
parser.add_argument("--run-dir", required=True)
parser.add_argument("--output-dir", required=True)
args = parser.parse_args()
run_dir = Path(args.run_dir)
out_dir = Path(args.output_dir)
out_dir.mkdir(parents=True, exist_ok=True)
status = json.loads((run_dir / "status.json").read_text())
assert status["complete"] and all(x["complete"] for x in status["runs"])
lengths = status["lengths"]
rows = []
groups = ("input_projection", "kda_operator", "output_projection",
          "moe_routed", "moe_other", "layer_other")
for run in status["runs"]:
    load = run["load"]
    trace_path = run_dir / f"load_{load}" / "layer_trace.jsonl"
    traces = [json.loads(s) for s in trace_path.read_text().splitlines() if s.strip()]
    traces = [x for x in traces if x["control"]["phase"] == "measurement"]
    index = {(x["control"]["rep"], x["control"]["length"], x["control"]["slot"]): x
             for x in traces}
    assert len(index) == status["reps"] * len(lengths) * 2
    for request in run["rows"]:
        length = request["length"]
        trace = index[(request["rep"], length, request["slot"])]
        ns = lambda value: value / 1e6
        layer_ms = ns(trace["layer_ns"]["total"])
        attention_ms = ns(trace["layer_ns"]["attention"])
        moe_ms = ns(trace["layer_ns"]["moe"])
        input_ms = ns(trace["attention_ns"]["input_projection"])
        operator_ms = ns(trace["attention_ns"]["operator_wall"])
        output_ms = ns(trace["attention_ns"]["output_projection"])
        moe_routed_ms = ns(trace["moe_ns"]["routed_experts"])
        moe_shared_ms = ns(trace["moe_ns"]["shared_experts"])
        moe_router_ms = ns(trace["moe_ns"]["router_projection"] +
                           trace["moe_ns"]["routing_topk"])
        phases = trace["operator_phase_ms"]
        phase_total = sum(phases.values())
        stage_ms = {
            "input_projection": input_ms,
            "kda_operator": operator_ms,
            "output_projection": output_ms,
            "moe_routed": moe_routed_ms,
            "moe_other": moe_ms - moe_routed_ms,
            "layer_other": layer_ms - input_ms - operator_ms - output_ms - moe_ms,
            "short_conv": phases["short_conv"],
            "gate_beta": phases["gate_beta"],
            "recurrence": phases["recurrence"],
            "gated_norm": phases["gated_norm"],
            "operator_residual": operator_ms - phases["short_conv"] -
                                    phases["gate_beta"] - phases["recurrence"] -
                                    phases["gated_norm"],
            "moe_shared": moe_shared_ms,
            "moe_router_topk": moe_router_ms,
            "moe_dispatch_other": moe_ms - moe_routed_ms - moe_shared_ms -
                                  moe_router_ms,
            "attention_total": attention_ms,
            "moe_total": moe_ms,
            "layer_total": layer_ms,
        }
        assert abs(sum(stage_ms[key] for key in groups) - layer_ms) < 1e-6
        assert abs(sum(stage_ms[key] for key in
                       ("short_conv", "gate_beta", "recurrence", "gated_norm",
                        "operator_residual")) - operator_ms) < 1e-5
        assert all(stage_ms[key] > -0.25 for key in groups), (length, stage_ms)
        row = {
            "load": load, "rep": request["rep"], "length": length,
            "slot": request["slot"], "request_id": request["request_id"],
            "output_ids": request["output_ids"],
            "ttft_ms": request["ttft_ms"], "e2e_ms": request["e2e_ms"],
            "stage_ms": stage_ms,
            "group_share_pct": {key: stage_ms[key] / layer_ms * 100 for key in groups},
            "detail_share_pct": {
                key: stage_ms[key] / layer_ms * 100 for key in
                ("short_conv", "gate_beta", "recurrence", "gated_norm",
                 "operator_residual", "moe_shared", "moe_router_topk",
                 "moe_dispatch_other")
            },
            "operator_phase_sum_ms": phase_total,
        }
        rows.append(row)
assert len(rows) == status["loads"] * status["reps"] * len(lengths) * 2
summary = {}
for length in lengths:
    samples = [x for x in rows if x["length"] == length]
    assert len(samples) == status["loads"] * status["reps"] * 2
    stage_keys = list(samples[0]["stage_ms"])
    typical = sorted(samples, key=lambda x: x["e2e_ms"])
    middle = typical[len(typical)//2 - 1:len(typical)//2 + 1]
    aa = []
    for load in range(status["loads"]):
        for rep in range(status["reps"]):
            a1 = next(x for x in samples if
                      (x["load"], x["rep"], x["slot"]) == (load, rep, "A1"))
            a2 = next(x for x in samples if
                      (x["load"], x["rep"], x["slot"]) == (load, rep, "A2"))
            aa.append({
                "load": load, "rep": rep,
                "layer_relative_pct": abs(a1["stage_ms"]["layer_total"] -
                                          a2["stage_ms"]["layer_total"]) /
                                      mean((a1["stage_ms"]["layer_total"],
                                            a2["stage_ms"]["layer_total"])) * 100,
                "recurrence_relative_pct": abs(a1["stage_ms"]["recurrence"] -
                                               a2["stage_ms"]["recurrence"]) /
                                           mean((a1["stage_ms"]["recurrence"],
                                                 a2["stage_ms"]["recurrence"])) * 100,
                "moe_relative_pct": abs(a1["stage_ms"]["moe_total"] -
                                        a2["stage_ms"]["moe_total"]) /
                                    mean((a1["stage_ms"]["moe_total"],
                                          a2["stage_ms"]["moe_total"])) * 100,
            })
    shares = {key: mean(x["group_share_pct"][key] for x in samples) for key in groups}
    assert abs(sum(shares.values()) - 100) < 1e-6
    summary[str(length)] = {
        "n": len(samples),
        "stage_median_ms": {key: median(x["stage_ms"][key] for x in samples)
                            for key in stage_keys},
        "group_share_mean_pct": shares,
        "detail_share_mean_pct": {
            key: mean(x["detail_share_pct"][key] for x in samples)
            for key in samples[0]["detail_share_pct"]
        },
        "e2e_typical_request": {
            "request_ids": [x["request_id"] for x in middle],
            "ttft_ms": mean(x["ttft_ms"] for x in middle),
            "total_ms": mean(x["e2e_ms"] for x in middle),
        },
        "aa_median_abs_relative_pct": {
            key: median(x[key] for x in aa) for key in
            ("layer_relative_pct", "recurrence_relative_pct", "moe_relative_pct")
        },
        "aa_pairs": aa,
        "output_ids": status["outputs_by_length"][str(length)],
    }
body = {
    "scope": "A3B KDA layer 1, current BF16 GPU-flow CPU baseline + reusable MoE workspace B, 64 cores",
    "run_dir": str(run_dir),
    "model_revision": status["model_revision"],
    "image_digest": status["image_digest"],
    "source_request": status["source_request"],
    "lengths": lengths, "loads": status["loads"], "reps": status["reps"],
    "phase_contract": "prefill-kernel=recurrence; prefill-KDA-layer=layer_total",
    "summary": summary, "samples": rows,
}
(out_dir / "summary.json").write_text(json.dumps(body, indent=2) + "\n")
with (out_dir / "breakdown.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["length", "n", "layer_ms", "recurrence_ms", "operator_ms",
                     "input_proj_pct", "kda_operator_pct", "output_proj_pct",
                     "moe_routed_pct", "moe_other_pct", "layer_other_pct",
                     "short_conv_pct", "gate_beta_pct", "recurrence_pct",
                     "gated_norm_pct", "aa_layer_median_pct"])
    for length in lengths:
        x = summary[str(length)]
        m = x["stage_median_ms"]
        p = x["group_share_mean_pct"]
        d = x["detail_share_mean_pct"]
        writer.writerow([
            length, x["n"], m["layer_total"], m["recurrence"], m["kda_operator"],
            p["input_projection"], p["kda_operator"], p["output_projection"],
            p["moe_routed"], p["moe_other"], p["layer_other"],
            d["short_conv"], d["gate_beta"], d["recurrence"],
            d["gated_norm"], x["aa_median_abs_relative_pct"]["layer_relative_pct"],
        ])
print(json.dumps({length: {
    "layer_ms": summary[str(length)]["stage_median_ms"]["layer_total"],
    "recurrence_ms": summary[str(length)]["stage_median_ms"]["recurrence"],
    "shares": summary[str(length)]["group_share_mean_pct"],
    "aa_layer_pct": summary[str(length)]["aa_median_abs_relative_pct"]["layer_relative_pct"],
} for length in lengths}))
