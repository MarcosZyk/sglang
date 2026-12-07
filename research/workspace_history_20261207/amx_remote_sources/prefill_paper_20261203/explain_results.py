"""Paired full-model operator/residual clocks; no inferred 20x layer timing."""
from pathlib import Path
import csv, json, math, statistics
assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
HERE = Path(__file__).resolve().parent
DEST = ROOT / "reports/kda_system/prefill_paper_20261203"
cfg = json.loads((HERE / "config.json").read_text())
paths = sorted((DEST / "serving").glob("main_*/status.json"))
attempts = [json.loads(p.read_text()) for p in paths]
loads = [d for d in attempts if d["complete"]]
assert all(d.get("error") and not d["rows"] and not d["warmups"] for d in attempts if not d["complete"])
assert len(loads) == 3 and all(d["complete"] for d in loads)
assert sorted(d["seed"] for d in loads) == cfg["model_load_seeds"]
rows = []
for length in cfg["lengths"]:
    processes = []
    for d in loads:
        raw = {r["arm"]: r for r in d["rows"]}
        groups = []
        for pair in d["pairs"]:
            if (pair["length"], pair["baseline"], pair["candidate"]) != (length, "G", "S3"):
                continue
            a, c, b = [raw[x] for x in pair["arms"]]
            model_a, model_b = a["metrics"]["model_prefill_ms"], b["metrics"]["model_prefill_ms"]
            graph_a, graph_b = a["all_kda_graph_wall_ms"], b["all_kda_graph_wall_ms"]
            model = (model_a + model_b) / 2
            graph = (graph_a + graph_b) / 2
            candidate_model = c["metrics"]["model_prefill_ms"]
            candidate_graph = c["all_kda_graph_wall_ms"]
            assert 0 < graph < model and 0 < candidate_graph < candidate_model
            residual = model - graph
            candidate_residual = candidate_model - candidate_graph
            graph_saving = graph - candidate_graph
            model_saving = model - candidate_model
            residual_saving = residual - candidate_residual
            assert abs(graph_saving + residual_saving - model_saving) < 1e-6
            groups.append({
                "round": pair["round"], "baseline_model_ms": model,
                "candidate_model_ms": candidate_model,
                "baseline_graph_ms": graph, "candidate_graph_ms": candidate_graph,
                "baseline_graph_fraction": graph / model,
                "baseline_residual_ms": residual, "candidate_residual_ms": candidate_residual,
                "graph_saved_ms": graph_saving, "model_saved_ms": model_saving,
                "residual_saved_ms": residual_saving,
                "graph_only_predicted_speedup": model / (model - graph_saving),
                "observed_model_speedup": model / candidate_model,
                "model_aa": abs(model_a-model_b)/model,
                "graph_aa": abs(graph_a-graph_b)/graph,
                "arms": pair["arms"],
            })
        assert len(groups) == cfg["rounds"]
        med = {k: statistics.median(r[k] for r in groups) for k in groups[0] if k not in ("arms", "round")}
        processes.append({"seed": d["seed"], **med, "triplets": groups})
    result = {"length": length}
    for k in processes[0]:
        if k not in ("seed", "triplets"):
            result[k] = statistics.median(p[k] for p in processes)
    for k in ("observed_model_speedup", "graph_only_predicted_speedup"):
        result[k] = math.exp(statistics.mean(math.log(p[k]) for p in processes))
    result["model_aa_max"] = max(r["model_aa"] for p in processes for r in p["triplets"])
    result["graph_aa_max"] = max(r["graph_aa"] for p in processes for r in p["triplets"])
    result["per_process"] = processes
    rows.append(result)
out = {
    "complete": True, "rows": rows,
    "scope": "Actual sum of 20 synchronous prefill operator wall clocks in the same model forward; includes input preparation, short convolution, gate, recurrence and gated norm. Excludes projections, MoE and full-attention layers.",
    "residual": "model forward minus actual accumulated operator wall clocks; includes all remaining work and measurement overhead.",
    "counterfactual": "Descriptive graph-only prediction holds measured baseline residual fixed. It is not an independently measured core-only counterfactual and does not establish causality.",
    "absolute_statistic": "Median of paired clocks within load, then median across loads. Medians of differences need not equal differences of displayed medians.",
    "speedup_statistic": "Median triplet ratio within load, then geometric mean across three independent loads.",
}
(DEST / "model_components.json").write_text(json.dumps(out, indent=2) + "\n")
fields = [k for k in rows[0] if k != "per_process"]
with (DEST / "model_components.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fields, lineterminator="\n")
    w.writeheader()
    w.writerows({k: r[k] for k in fields} for r in rows)
print("PAPER_MODEL_COMPONENTS_COMPLETE", len(rows), flush=True)
