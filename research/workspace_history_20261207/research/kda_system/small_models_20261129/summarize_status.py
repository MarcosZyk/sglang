"""Summarize independent, non-overlapping layer timing buckets from raw traces."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

PHASES = ("prepare", "short_conv", "gate_beta", "recurrence", "gated_norm")


def buckets(trace):
    s = trace["stage_ms"]
    attention = trace.get("attention", {})
    operator = attention.get("operator_ms", trace.get("operator_ms"))
    projection = attention.get(
        "attention_projection_ms",
        s.get("input_projection_fused", 0) + s.get("input_projection_unfused", 0),
    )
    output_projection = attention.get("output_projection_ms", s.get("output_projection", 0))
    result = {
        "input_norm": s["input_norm"],
        "attention_prepare_other": s["attention_prepare"] - s["input_norm"],
        "input_projection": projection,
        "KDA_operator": operator,
        "output_projection": output_projection,
        "attention_other": s["attention"] - projection - operator - output_projection,
        "attention_finish": s["attention_finish"],
        "post_norm": s["post_norm"],
        "ffn_prepare_other": s["ffn_prepare"] - s["post_norm"],
        "ffn_finish": s["ffn_finish"],
        "layer_other": trace["layer_ms"] - sum(
            s[key] for key in (
                "attention_prepare", "attention", "attention_finish",
                "ffn_prepare", "mlp", "ffn_finish"
            )
        ),
    }
    if "shared_experts" in s:
        result.update({
            "MoE_shared": s["shared_experts"],
            "MoE_router": s["router_projection"],
            "MoE_topk": s["routing_topk"],
            "MoE_routed": s["routed_experts"],
            "MoE_other": s["mlp"] - sum(
                s[key] for key in (
                    "shared_experts", "router_projection", "routing_topk",
                    "routed_experts"
                )
            ),
        })
    else:
        result.update({
            "MLP_gate_up": s["mlp_gate_up"],
            "MLP_activation": s["mlp_activation"],
            "MLP_down": s["mlp_down"],
            "MLP_other": s["mlp"] - sum(
                s[key] for key in ("mlp_gate_up", "mlp_activation", "mlp_down")
            ),
        })
    assert abs(sum(result.values()) - trace["layer_ms"]) < 0.02, result
    assert min(result.values()) > -0.02, result
    return result


def summarize(path):
    status = json.loads(Path(path).read_text())
    assert status["complete"], status.get("error")
    samples = status["measurement_rows"]
    assert len(samples) >= 3
    traces = [row["layer_trace"] for row in samples]
    first = traces[0]
    assert all((t.get("tokens") or t["attention"]["mixed_shape"][0]) == 1024 for t in traces)
    assert all((t.get("operator_calls") or 1) == 1 for t in traces)
    if "attention" in first:
        phase_rows = [t["attention"]["operator_phases_ms"] for t in traces]
        op_rows = [t["attention"]["operator_ms"] for t in traces]
    else:
        phase_rows = [t["operator_phases_ms"] for t in traces]
        op_rows = [t["operator_ms"] for t in traces]
    layer_rows = [t["layer_ms"] for t in traces]
    all_buckets = [buckets(t) for t in traces]
    layer_median = median(layer_rows)
    medians = {
        key: median(row[key] for row in all_buckets)
        for key in all_buckets[0]
    }
    means = {
        key: mean(row[key] for row in all_buckets)
        for key in all_buckets[0]
    }
    layer_mean = mean(layer_rows)
    result = {
        "status_file": str(path),
        "n": len(samples),
        "tokens": first.get("tokens") or first["attention"]["mixed_shape"][0],
        "layer_id": first["layer_id"],
        "layer_ms": {
            "median": layer_median,
            "mean": layer_mean,
            "min": min(layer_rows),
            "max": max(layer_rows),
            "samples": layer_rows,
        },
        "operator_ms": {
            "median": median(op_rows),
            "mean": mean(op_rows),
            "min": min(op_rows),
            "max": max(op_rows),
            "samples": op_rows,
        },
        "operator_phases_ms": {
            phase: median(row[i] for row in phase_rows)
            for i, phase in enumerate(PHASES)
        },
        "operator_phases_mean_ms": {
            phase: mean(row[i] for row in phase_rows)
            for i, phase in enumerate(PHASES)
        },
        "buckets_ms": medians,
        "buckets_mean_ms": means,
        "buckets_mean_percent_of_layer": {
            key: 100 * value / layer_mean for key, value in means.items()
        },
        "buckets_percent_of_layer": {
            key: 100 * value / layer_median for key, value in medians.items()
        },
        "all_samples_buckets_ms": all_buckets,
        "output_ids_stable": len({tuple(row["output_ids"]) for row in samples}) == 1,
    }
    assert result["output_ids_stable"]
    assert abs(sum(means.values()) - layer_mean) < 0.02
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("status_json", nargs="+")
    parser.add_argument("--output")
    args = parser.parse_args()
    summaries = [summarize(path) for path in args.status_json]
    body = json.dumps(summaries, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        Path(args.output).write_text(body)
    print(body)
