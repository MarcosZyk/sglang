"""Summarize A3B length-scaling allocator audit from completed Docker traces."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

assert Path("/.dockerenv").exists()
parser = argparse.ArgumentParser()
parser.add_argument("--default-run", type=Path, required=True)
parser.add_argument("--heap-run", type=Path, action="append", required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

def record(trace, request):
    assert trace["mode"] == "EXTEND"
    assert trace["tokens"] == request["length"] and trace["batch_size"] == 1
    assert trace["operator_calls"] == trace["moe_cpu_calls"] == 1
    assert trace["moe_backend"]["experts_amx"]
    ms = lambda ns: ns / 1e6
    layer = ms(trace["layer_ns"]["total"])
    attention = trace["attention_ns"]
    phases = trace["operator_phase_ms"]
    moe = trace["moe_ns"]
    audit = trace["scale_audit"]
    op = ms(attention["operator_wall"])
    moe_total = ms(trace["layer_ns"]["moe"])
    routed = ms(moe["routed_experts"])
    shared = ms(moe["shared_experts"])
    router = ms(moe["router_projection"] + moe["routing_topk"])
    stage = {
        "layer_total": layer,
        "input_projection": ms(attention["input_projection"]),
        "fused_amx": audit["fused_amx_ms"],
        "fg_bmm": audit["fg_bmm_ms"],
        "short_conv": phases["short_conv"],
        "gate_beta": phases["gate_beta"],
        "recurrence": phases["recurrence"],
        "gated_norm": phases["gated_norm"],
        "operator_residual": op - sum(phases.values()),
        "output_projection": ms(attention["output_projection"]),
        "moe_routed": routed,
        "moe_shared": shared,
        "moe_router_topk": router,
        "moe_dispatch_other": moe_total - routed - shared - router,
        "moe_other": moe_total - routed,
        "layer_other": layer - ms(attention["input_projection"]) - op -
                       ms(attention["output_projection"]) - moe_total,
        "attention_gap": ms(attention["total"] - attention["input_projection"] -
                            attention["metadata"] - attention["operator_wall"] -
                            attention["output_projection"]),
    }
    faults = {name: int(audit[name]) for name in (
        "input_projection_minflt", "fused_amx_minflt", "fg_bmm_minflt",
        "kda_operator_minflt", "moe_minflt", "layer_minflt"
    )}
    return {
        "length": request["length"], "rep": request["rep"], "slot": request["slot"],
        "output_ids": request["output_ids"],
        "ttft_ms": request["ttft_ms"], "e2e_ms": request["e2e_ms"],
        "stage_ms": stage, "faults": faults,
        "routing": {name: int(audit[name]) for name in (
            "expert_assignments", "active_experts", "padded_expert_rows_32",
            "max_expert_rows"
        )},
    }

def load(run_dir, mode):
    status = json.loads((run_dir / "status.json").read_text())
    assert status["complete"] and len(status["runs"]) == 1
    assert status["runs"][0]["complete"]
    assert status["runs"][0]["allocator_mode"] == mode
    traces = [json.loads(s) for s in
              (run_dir / "load_0/layer_trace.jsonl").read_text().splitlines() if s.strip()]
    traces = [x for x in traces if x["control"]["phase"] == "measurement"]
    index = {(x["control"]["rep"], x["control"]["length"], x["control"]["slot"]): x
             for x in traces}
    assert len(index) == status["reps"] * len(status["lengths"]) * 2
    rows = [
        record(index[(q["rep"], q["length"], q["slot"])], q)
        for q in status["rows"]
    ]
    assert len(rows) == len(index)
    assert all(r["routing"]["expert_assignments"] == r["length"] * 8 for r in rows)
    return status, rows

runs = [(args.default_run, "default"), *[(p, "heap") for p in args.heap_run]]
loaded = [load(path, mode) for path, mode in runs]
base = loaded[0][0]
for status, rows in loaded[1:]:
    assert status["model_revision"] == base["model_revision"]
    assert status["image_digest"] == base["image_digest"]
    assert status["command"] == base["command"]
    assert status["kda_receipt"]["source_sha256"] == base["kda_receipt"]["source_sha256"]
    assert status["conv_receipt"]["source_sha256"] == base["conv_receipt"]["source_sha256"]
    assert status["moe_binary_sha256"] == base["moe_binary_sha256"]
    assert status["outputs_by_length"] == base["outputs_by_length"]
    assert status["lengths"] == base["lengths"]

def summarize(group):
    all_rows = [r for _, rows in group for r in rows]
    out = {}
    for length in base["lengths"]:
        same = [r for r in all_rows if r["length"] == length]
        keys = same[0]["stage_ms"].keys()
        fault_keys = same[0]["faults"].keys()
        routing_keys = same[0]["routing"].keys()
        process = []
        for status, rows in group:
            cases = [r for r in rows if r["length"] == length]
            assert len(cases) == status["reps"] * 2
            typical = sorted(cases, key=lambda x: x["e2e_ms"])
            middle = typical[len(typical)//2-1:len(typical)//2+1]
            aa = []
            for rep in range(status["reps"]):
                a = next(x for x in cases if x["rep"] == rep and x["slot"] == "A1")
                b = next(x for x in cases if x["rep"] == rep and x["slot"] == "A2")
                aa.append(abs(a["stage_ms"]["layer_total"] -
                              b["stage_ms"]["layer_total"]) /
                          mean((a["stage_ms"]["layer_total"],
                                b["stage_ms"]["layer_total"])) * 100)
            process.append({
                "started_utc": status["started_utc"],
                "stage_median_ms": {k: median(r["stage_ms"][k] for r in cases) for k in keys},
                "e2e_prefill_ms": mean(r["ttft_ms"] for r in middle),
                "e2e_total_ms": mean(r["e2e_ms"] for r in middle),
                "aa_layer_median_pct": median(aa),
            })
        out[str(length)] = {
            "n": len(same),
            "stage_median_ms": {k: median(r["stage_ms"][k] for r in same) for k in keys},
            "faults_median": {k: median(r["faults"][k] for r in same) for k in fault_keys},
            "routing_median": {k: median(r["routing"][k] for r in same) for k in routing_keys},
            "share_mean_pct": {
                "recurrence": mean(100*r["stage_ms"]["recurrence"] /
                                   r["stage_ms"]["layer_total"] for r in same),
                "input_projection": mean(100*r["stage_ms"]["input_projection"] /
                                         r["stage_ms"]["layer_total"] for r in same),
                "moe_routed": mean(100*r["stage_ms"]["moe_routed"] /
                                   r["stage_ms"]["layer_total"] for r in same),
            },
            "e2e_prefill_ms": median(p["e2e_prefill_ms"] for p in process),
            "e2e_total_ms": median(p["e2e_total_ms"] for p in process),
            "process": process,
        }
    return out

default_group = [loaded[0]]
heap_group = loaded[1:]
body = {
    "scope": "A3B layer 1, BF16, batch 1, 64 cores, one output token",
    "default_run": str(args.default_run),
    "heap_runs": [str(x) for x in args.heap_run],
    "model_revision": base["model_revision"],
    "image_digest": base["image_digest"],
    "kernel_source_sha256": base["kda_receipt"]["source_sha256"],
    "conv_source_sha256": base["conv_receipt"]["source_sha256"],
    "moe_binary_sha256": base["moe_binary_sha256"],
    "lengths": base["lengths"],
    "outputs_match": True,
    "default": summarize(default_group),
    "heap": summarize(heap_group),
}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(body, indent=2) + "\n")
print(args.output)
