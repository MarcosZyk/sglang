"""Summarize full A3B KDA layer (3 loads) and selected MoE C++ phases (1 load)."""
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

MAIN = Path("/workspace/reports/kda_system/moe_workspace_20261129/a3b_ab_20261129T012614Z")
DIAG = Path(sys.argv[1])
main_status = json.loads((MAIN / "status.json").read_text())
diag_status = json.loads((DIAG / "status.json").read_text())
assert main_status["complete"] and diag_status["complete"]
assert main_status["input_tokens"] == diag_status["input_tokens"] == 1024
assert main_status["model_revision"] == diag_status["model_revision"]
assert diag_status["loads"] == 1 and diag_status["repetitions"] == 6


def trace_rows(root, load):
    rows = [
        json.loads(s) for s in (root / f"load_{load}" / "layer_trace.jsonl").read_text().splitlines()
        if s.strip()
    ]
    return {
        (r["control"]["rep"], r["control"]["variant"]): r
        for r in rows if r["control"]["phase"] == "measurement"
    }


def med(values):
    return statistics.median(values)


LAYER = {
    "layer_total": lambda r: r["layer_ns"]["total"] / 1e6,
    "attention_prepare": lambda r: r["layer_ns"]["attention_prepare"] / 1e6,
    "attention": lambda r: r["layer_ns"]["attention"] / 1e6,
    "attention_finish": lambda r: r["layer_ns"]["attention_finish"] / 1e6,
    "ffn_prepare": lambda r: r["layer_ns"]["ffn_prepare"] / 1e6,
    "moe_forward": lambda r: r["layer_ns"]["moe"] / 1e6,
    "ffn_finish": lambda r: r["layer_ns"]["ffn_finish"] / 1e6,
    "layer_other": lambda r: (r["layer_ns"]["total"] - sum(r["layer_ns"][n] for n in (
        "attention_prepare", "attention", "attention_finish",
        "ffn_prepare", "moe", "ffn_finish"))) / 1e6,
    "input_projection": lambda r: r["attention_ns"]["input_projection"] / 1e6,
    "attention_metadata": lambda r: r["attention_ns"]["metadata"] / 1e6,
    "kda_operator": lambda r: r["attention_ns"]["operator_wall"] / 1e6,
    "output_projection": lambda r: r["attention_ns"]["output_projection"] / 1e6,
    "attention_other": lambda r: (r["attention_ns"]["total"] - sum(r["attention_ns"][n] for n in (
        "input_projection", "metadata", "operator_wall", "output_projection"))) / 1e6,
    "kda_prepare": lambda r: r["operator_phase_ms"]["prepare"],
    "short_conv": lambda r: r["operator_phase_ms"]["short_conv"],
    "gate_beta": lambda r: r["operator_phase_ms"]["gate_beta"],
    "recurrence": lambda r: r["operator_phase_ms"]["recurrence"],
    "gated_norm": lambda r: r["operator_phase_ms"]["gated_norm"],
    "kda_operator_other": lambda r: r["attention_ns"]["operator_wall"] / 1e6 - sum(
        r["operator_phase_ms"][n] for n in (
            "prepare", "short_conv", "gate_beta", "recurrence", "gated_norm")),
    "shared_experts": lambda r: r["moe_ns"]["shared_experts"] / 1e6,
    "router_projection": lambda r: r["moe_ns"]["router_projection"] / 1e6,
    "routing_topk": lambda r: r["moe_ns"]["routing_topk"] / 1e6,
    "routed_experts_module": lambda r: r["moe_ns"]["routed_experts"] / 1e6,
    "moe_other": lambda r: (r["layer_ns"]["moe"] - sum(r["moe_ns"][n] for n in (
        "shared_experts", "router_projection", "routing_topk", "routed_experts"))) / 1e6,
    "routed_moe_op": lambda r: r["moe_workspace"]["op_wall_ms"],
}
main_traces = [trace_rows(MAIN, i) for i in range(3)]
layer = {}
for name, fn in LAYER.items():
    processes = []
    for load, records in enumerate(main_traces):
        baselines, candidates, a1s, a2s = [], [], [], []
        for rep in range(6):
            a1 = fn(records[(rep, "A1")])
            b = fn(records[(rep, "B")])
            a2 = fn(records[(rep, "A2")])
            baselines.append((a1 + a2) / 2)
            candidates.append(b)
            a1s.append(a1)
            a2s.append(a2)
        processes.append(dict(
            load=load, baseline_ms=statistics.mean(baselines),
            candidate_ms=statistics.mean(candidates),
            aa_ratio=statistics.mean(a1s) / statistics.mean(a2s),
        ))
    layer[name] = dict(
        baseline_ms=med(p["baseline_ms"] for p in processes),
        candidate_ms=med(p["candidate_ms"] for p in processes),
        processes=processes,
    )

phases = (
    "setup_and_init", "sort_and_align", "workspace_prepare",
    "gemm1_and_activation", "gemm2_and_route_weight", "topk_reduce",
    "dispatch_other", "operator_total", "cpp_wrapper_total",
)
MOE = {name: (lambda r, n=name: r["moe_internal_ms"][n]) for name in phases}
MOE.update({
    "return_and_destruct": lambda r: r["moe_internal_ms"]["cpp_wrapper_total"] - r["moe_internal_ms"]["operator_total"],
    "python_dispatch": lambda r: r["moe_profile_call_ms"] - r["moe_internal_ms"]["cpp_wrapper_total"],
    "routed_module_outer": lambda r: r["moe_ns"]["routed_experts"] / 1e6 - r["moe_profile_call_ms"],
    "routed_module": lambda r: r["moe_ns"]["routed_experts"] / 1e6,
    "moe_forward": lambda r: r["layer_ns"]["moe"] / 1e6,
})
diag_traces = trace_rows(DIAG, 0)
assert len(diag_traces) == 18
moe = {}
for name, fn in MOE.items():
    pairs = []
    for rep in range(6):
        a1, b, a2 = (diag_traces[(rep, v)] for v in ("A1", "B", "A2"))
        values = dict(a1=fn(a1), b=fn(b), a2=fn(a2))
        values["baseline"] = (values["a1"] + values["a2"]) / 2
        pairs.append(values)
    moe[name] = dict(
        baseline_ms=statistics.mean(p["baseline"] for p in pairs),
        candidate_ms=statistics.mean(p["b"] for p in pairs),
        baseline_range=[min(p["baseline"] for p in pairs), max(p["baseline"] for p in pairs)],
        candidate_range=[min(p["b"] for p in pairs), max(p["b"] for p in pairs)],
        pairs=pairs,
    )
out = dict(
    main=str(MAIN), diagnostic=str(DIAG),
    layer=layer, moe_internal=moe,
    diagnostic_outputs=sorted({str(x["output_ids"]) for x in diag_status["rows"]}),
    diagnostic_variants={
        v: sum(x["variant"] == v for x in diag_status["rows"])
        for v in ("A1", "B", "A2")
    },
)
(DIAG / "breakdown_summary.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps({
    "layer": {k: {x: v[x] for x in ("baseline_ms", "candidate_ms")} for k, v in layer.items()},
    "moe_internal": {k: {x: v[x] for x in ("baseline_ms", "candidate_ms")} for k, v in moe.items()},
}, indent=2), flush=True)
