"""Check five prefill lengths within one A3B model load."""
import json
import statistics as st
import sys
from pathlib import Path

run = Path(sys.argv[1])
here = Path("/workspace/research/kda_system/allocator_reuse_20261129")
status = json.loads((run / "status.json").read_text())
assert status["complete"] and status["loads"] == 1
layers = [json.loads(s) for s in (run / "load_0/layer_trace.jsonl").read_text().splitlines() if s]
pools = [json.loads(s) for s in (run / "load_0/pool_trace.jsonl").read_text().splitlines() if s]
default = json.loads((Path("/workspace/research/kda_system/a3b_length_sweep_20261129/scale_audit_evidence/scale_audit_20261129T105435Z/status.json")).read_text())
out = {"run": str(run), "lengths": {}}
for length in (1024,1536,2048,3072,4096):
    xs = [x for x in layers if x["control"]["phase"]=="measurement" and x["control"]["length"]==length]
    ps = [x for x in pools if x["control"]["phase"]=="measurement" and x["control"]["length"]==length]
    assert len(xs)==len(ps)==4
    assert status["outputs_by_length"][str(length)] == default["outputs_by_length"][str(length)]
    med = lambda ys: st.median(ys)
    layer = med(x["layer_ns"]["total"]/1e6 for x in xs)
    attn = med(x["attention_ns"]["total"]/1e6 for x in xs)
    moe = med(x["layer_ns"]["moe"]/1e6 for x in xs)
    op = med(x["attention_ns"]["operator_wall"]/1e6 for x in xs)
    stages = {name:med(x["operator_phase_ms"][name] for x in xs)
              for name in ("short_conv","gate_beta","recurrence","gated_norm")}
    norm_samples = [x["operator_phase_ms"]["gated_norm"] for x in xs]
    out["lengths"][str(length)] = {
        "layer_ms":layer,"attention_pct":100*attn/layer,
        "moe_pct":100*moe/layer,"operator_pct":100*op/layer,
        "recurrence_pct":100*stages["recurrence"]/layer,
        "gated_norm_ms":stages["gated_norm"],
        "gated_norm_samples_ms":norm_samples,
        "input_projection_ms":med(x["attention_ns"]["input_projection"]/1e6 for x in xs),
        "output_projection_ms":med(x["attention_ns"]["output_projection"]/1e6 for x in xs),
        "stages_ms":stages,
        "layer_faults":[x["scale_audit"]["layer_minflt"] for x in xs],
        "pool_misses":[x["pool_after"]["misses"]-x["pool_before"]["misses"] for x in ps],
    }
path=here/"results/paired_proportions.json"
path.write_text(json.dumps(out,indent=2)+"\n")
for length,x in out["lengths"].items():
    print(length,"layer",round(x["layer_ms"],2),"attention%",round(x["attention_pct"],1),
          "moe%",round(x["moe_pct"],1),"recurrence%",round(x["recurrence_pct"],1),
          "norm_ms",round(x["gated_norm_ms"],3),"norm_samples",[round(v,3) for v in x["gated_norm_samples_ms"]],
          "faults",x["layer_faults"],"misses",x["pool_misses"])
print("SAVED",path)
