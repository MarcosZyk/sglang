"""Formal A3B KDA-layer percentages across prefill lengths."""
import json
import statistics as st
from pathlib import Path

ROOT = Path("/workspace")
HERE = ROOT / "research/kda_system/allocator_reuse_20261129"
RUNS = {
    "main": ROOT / "reports/kda_system/a3b_allocator_pool_20261129/pool_sweep_20261129T111923Z",
    "intermediate": ROOT / "reports/kda_system/a3b_allocator_pool_20261129/pool_sweep_20261129T112501Z",
}
ITEMS = (
    "input_projection", "short_conv", "gate_beta", "recurrence",
    "gated_norm", "operator_other", "output_projection",
    "attention_other", "moe", "layer_other",
)

def read(run):
    out = []
    for path in sorted(run.glob("load_*/layer_trace.jsonl")):
        for line in path.read_text().splitlines():
            x = json.loads(line)
            if x["control"]["phase"] == "measurement":
                out.append(x)
    return out

def ms(x, path):
    value = x
    for key in path:
        value = value[key]
    return value / 1e6

def component(x):
    op = x["operator_phase_ms"]
    attn = x["attention_ns"]
    layer = x["layer_ns"]
    input_proj = attn["input_projection"] / 1e6
    op_wall = attn["operator_wall"] / 1e6
    output_proj = attn["output_projection"] / 1e6
    attn_total = attn["total"] / 1e6
    moe = layer["moe"] / 1e6
    total = layer["total"] / 1e6
    item = {
        "input_projection": input_proj,
        "short_conv": op["short_conv"],
        "gate_beta": op["gate_beta"],
        "recurrence": op["recurrence"],
        "gated_norm": op["gated_norm"],
        "operator_other": op_wall - sum(op.values()) + op["prepare"],
        "output_projection": output_proj,
        "attention_other": attn_total - input_proj - op_wall - output_proj,
        "moe": moe,
        "layer_other": total - attn_total - moe,
    }
    assert abs(sum(item.values()) - total) < 0.001
    assert min(item.values()) > -0.5, item
    return total, attn_total, op_wall, item

all_rows = {name: read(path) for name, path in RUNS.items()}
result = {"source_runs": {name: str(path.relative_to(ROOT)) for name, path in RUNS.items()}, "lengths": {}}
for length in (1024,1536,2048,3072,4096):
    run_name = "intermediate" if length in (1536,3072) else "main"
    rows = [x for x in all_rows[run_name] if x["control"]["length"] == length]
    assert len(rows) == (4 if run_name == "intermediate" else 8)
    vals = [component(x) for x in rows]
    total = st.median(v[0] for v in vals)
    attn = st.median(v[1] for v in vals)
    op = st.median(v[2] for v in vals)
    med = {name: st.median(v[3][name] for v in vals) for name in ITEMS}
    pct = {name: 100 * value / total for name, value in med.items()}
    result["lengths"][str(length)] = {
        "n": len(rows), "loads": 1 if run_name == "intermediate" else 2,
        "layer_ms": total, "attention_ms": attn, "operator_ms": op,
        "moe_ms": med["moe"], "attention_pct": 100*attn/total,
        "operator_pct": 100*op/total, "moe_pct": pct["moe"],
        "recurrence_pct": pct["recurrence"],
        "components_ms": med, "components_pct": pct,
        "minflt": [x["scale_audit"]["layer_minflt"] for x in rows],
    }
path = HERE / "results/proportions.json"
path.write_text(json.dumps(result, indent=2) + "\n")
for length, x in result["lengths"].items():
    print(length, "n", x["n"], "layer", round(x["layer_ms"],2),
          "attention",round(x["attention_pct"],1),
          "operator",round(x["operator_pct"],1),
          "moe",round(x["moe_pct"],1),
          "recurrence",round(x["recurrence_pct"],1),
          "components_pct", {k: round(v,1) for k,v in x["components_pct"].items()})
print("SAVED",path)
