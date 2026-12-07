"""Aggregate selected-layer clocks by request repetition, preserving raw rows."""
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import statistics

assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
OUT=ROOT/"reports/kda_system/short_conv_support_20261127/unified_operator_20261128/layer_profile_v1"
status=json.loads((OUT/"status.json").read_text())
assert status["complete"] and status["trace"]["measured_records"]==390
raw=(OUT/"layer_trace.jsonl").read_bytes()
rows=[json.loads(line) for line in raw.splitlines() if line]
measured=[row for row in rows if row["control"]["phase"]=="measurement"]
assert len(measured)==390
PHASES=("prepare","short_conv","gate_beta","recurrence","gated_norm")
STAGES=("attention_prepare","attention","attention_finish","ffn_prepare","moe","ffn_finish")
MOE=("shared_experts","router_projection","routing_topk","routed_experts")


def flatten(row):
    l={k:v/1e6 for k,v in row["layer_ns"].items()}
    a={k:v/1e6 for k,v in row["attention_ns"].items()}
    m={k:v/1e6 for k,v in row["moe_ns"].items()}
    p=row["operator_phase_ms"]
    d={"layer_total":l["total"],"attention_total":a["total"],
       "operator_wall":a["operator_wall"],"moe_total":l["moe"]}
    for k in STAGES: d["layer_"+k]=l[k]
    for k,v in a.items(): d["attention_"+k]=v
    for k in PHASES: d["operator_"+k]=p[k]
    for k in MOE: d["moe_"+k]=m[k]
    d["layer_other"]=l["total"]-sum(l[k] for k in STAGES)
    d["attention_other"]=a["total"]-sum(a[k] for k in
        ("input_projection","metadata","operator_wall","output_projection"))
    d["operator_dispatch_other"]=a["operator_wall"]-sum(p[k] for k in PHASES)
    d["moe_other"]=l["moe"]-sum(m[k] for k in MOE)
    for key in ("layer_other","attention_other","operator_dispatch_other","moe_other"):
        assert d[key]>-0.05,(key,d[key],row["control"],row["mode"])
    return d


def name(row):
    case=row["control"]["case_id"]
    if case=="M_B1":
        return "B1_prefill_1286" if row["mode"]=="EXTEND" else "B1_decode"
    assert case=="M_B4_equal"
    if row["mode"]=="DECODE": return "B4_decode"
    if row["tokens"]==4096: return "B4_prefill_chunk1_4096"
    assert row["tokens"]==1048
    return "B4_prefill_chunk2_1048"


groups=defaultdict(list)
for row in measured:
    assert row["layer_id"]==1 and row["operator_calls"]==1
    groups[name(row)].append(row)
expected={
    "B1_prefill_1286":6,"B4_prefill_chunk1_4096":6,
    "B4_prefill_chunk2_1048":6,"B1_decode":186,"B4_decode":186,
}
assert {k:len(v) for k,v in groups.items()}==expected
order=list(expected)
profile={}
for group in order:
    members=groups[group]
    by_rep=defaultdict(list)
    for row in members:
        by_rep[row["control"]["rep"]].append(flatten(row))
    assert set(by_rep)==set(range(6))
    rep_means={}
    for rep, values in by_rep.items():
        keys=values[0].keys()
        rep_means[rep]={key:statistics.mean(v[key] for v in values) for key in keys}
    keys=next(iter(rep_means.values())).keys()
    median={k:statistics.median(rep_means[r][k] for r in range(6)) for k in keys}
    low={k:min(rep_means[r][k] for r in range(6)) for k in keys}
    high={k:max(rep_means[r][k] for r in range(6)) for k in keys}
    totals={k:sum(flatten(row)[k] for row in members) for k in keys}
    share_layer={k:100*totals[k]/totals["layer_total"] for k in keys}
    share_attention={k:100*totals[k]/totals["attention_total"] for k in keys}
    share_operator={k:100*totals[k]/totals["operator_wall"] for k in keys}
    share_moe={k:100*totals[k]/totals["moe_total"] for k in keys}
    profile[group]=dict(
        samples=len(members),repetitions=6,
        samples_per_repetition=len(members)//6,
        observed_geometry=[dict(mode=x["mode"],tokens=x["tokens"],batch_size=x["batch_size"],
                                extend_seq_lens_cpu=x["extend_seq_lens_cpu"],
                                extend_prefix_lens_cpu=x["extend_prefix_lens_cpu"])
                           for x in members[:1]],
        median_ms=median,min_rep_mean_ms=low,max_rep_mean_ms=high,
        share_of_layer_pct=share_layer,
        share_of_attention_pct=share_attention,
        share_of_operator_pct=share_operator,
        share_of_moe_pct=share_moe,
        repetition_mean_ms=rep_means,
    )

summary=dict(
    complete=True,
    scope="A3B KDA decoder layer 1, optimized unified C++ operator, no shadow",
    measurement="6 repeated requests per case; prefill is one forward per chunk; decode is the mean of 31 token forwards within each request, then the median across 6 requests",
    share_definition="sum(component wall times)/sum(parent wall times) over the same measured forwards; excludes startup and shape warmups",
    trace_sha256=hashlib.sha256(raw).hexdigest(),
    runner_sha256=status["source_sha256"]["research/kda_system/short_conv_support_20261127/unified_operator_20261128/layer_profile_20261128/run_profile.py"],
    source_sha256=status["source_sha256"],
    image_digest=status["image_digest"],model_revision=status["model_revision"],
    groups=profile,
)
(OUT/"profile_summary.json").write_text(json.dumps(summary,indent=2)+"\n")


def val(group,key):
    return profile[group]["median_ms"][key]
def share(group,key,parent="layer"):
    return profile[group][f"share_of_{parent}_pct"][key]
def cell(group,key,parent="layer"):
    return f"{val(group,key):.2f} ({share(group,key,parent):.1f}%)"
def range_cell(group,key):
    item=profile[group]
    return f"{item['median_ms'][key]:.2f} [{item['min_rep_mean_ms'][key]:.2f}, {item['max_rep_mean_ms'][key]:.2f}]"

labels={
 "B1_prefill_1286":"B1 prefill, 1286 tokens",
 "B4_prefill_chunk1_4096":"B4 prefill chunk 1, 4096 tokens",
 "B4_prefill_chunk2_1048":"B4 prefill chunk 2, 1048 tokens",
 "B1_decode":"B1 decode, 1 token/request",
 "B4_decode":"B4 decode, 1 token/request",
}
lines=[
"# A3B KDA decoder layer 1: unified operator profile",
"",
"Normal optimized-core path, shadow disabled. Six measured requests per cohort after two shape warmups. Decode values are per forward: average over 31 decode forwards within a request, then median over six requests. Brackets are the min/max of the six request-level values. Percentages use summed wall times over the same measured forwards, so independently reported medians need not add exactly.",
"",
"All five cohorts used the same model revision and a 64-worker CPU affinity configuration (the runner verified its own affinity; worker placement was not separately probed). No radix cache, no speculative path, no CPU graph. B4 prefill was actually split into 4096-token and 1048-token forwards. Model outputs were stable across repetitions. Host cores were not isolated from other workloads, so the bracketed spread matters. These are instrumented diagnostic clocks, not an unprofiled seven-metric speedup campaign.",
"",
"## Whole decoder layer",
"",
"| Execution shape | Layer total ms | KDA attention ms (% layer) | Unified op ms (% layer) | MoE ms (% layer) | Recurrence ms (% layer) |",
"|---|---:|---:|---:|---:|---:|",
]
for g in order:
    lines.append(f"| {labels[g]} | {range_cell(g,'layer_total')} | {cell(g,'layer_attention')} | {cell(g,'operator_wall')} | {cell(g,'layer_moe')} | {cell(g,'operator_recurrence')} |")
lines += [
    "", "## Main observations", "",
    f"- B1 prefill: recurrence {cell('B1_prefill_1286','operator_recurrence')} of the full decoder layer; gated RMSNorm {cell('B1_prefill_1286','operator_gated_norm')}, short convolution {cell('B1_prefill_1286','operator_short_conv')}, and MoE {cell('B1_prefill_1286','layer_moe')}.",
    f"- First B4 prefill chunk: input projection {cell('B4_prefill_chunk1_4096','attention_input_projection')}, gated RMSNorm {cell('B4_prefill_chunk1_4096','operator_gated_norm')}, short convolution {cell('B4_prefill_chunk1_4096','operator_short_conv')}, and recurrence {cell('B4_prefill_chunk1_4096','operator_recurrence')}.",
    f"- B4 decode: layer {val('B4_decode','layer_total'):.2f} ms, including MoE {cell('B4_decode','layer_moe')}, input projection {cell('B4_decode','attention_input_projection')}, short convolution {cell('B4_decode','operator_short_conv')}, and recurrence {cell('B4_decode','operator_recurrence')}.",
    "- The residual outside named C++ phases includes operator entry/return and temporary tensor cleanup. The separate attention residual includes Python wrapper work and temporary release; these clocks do not isolate allocator or dispatcher costs.",
    "", "## Disjoint layer breakdown", "",
"| Component | B1 prefill 1286 ms (% layer) | B4 prefill 4096 ms (% layer) | B4 prefill 1048 ms (% layer) | B1 decode ms (% layer) | B4 decode ms (% layer) |",
"|---|---:|---:|---:|---:|---:|"]
parts=[
("Attention boundary prepare","layer_attention_prepare"),
("Input projection","attention_input_projection"),
("Sequence metadata","attention_metadata"),
("C++ weight/setup","operator_prepare"),
("Short convolution","operator_short_conv"),
("Gate and beta","operator_gate_beta"),
("KDA recurrence","operator_recurrence"),
("Gated RMSNorm","operator_gated_norm"),
("Operator entry/return and temporary cleanup (unattributed)","operator_dispatch_other"),
("Output projection","attention_output_projection"),
("Other attention path (unattributed)","attention_other"),
("Attention boundary finish","layer_attention_finish"),
("FFN boundary prepare","layer_ffn_prepare"),
("MoE/FFN","layer_moe"),
("FFN boundary finish","layer_ffn_finish"),
("Other layer wrapper","layer_other"),
]
for label,key in parts:
    lines.append("| "+label+" | "+" | ".join(cell(g,key) for g in order)+" |")
lines += ["","## Inside the unified C++ operator","",
"| Component | B1 prefill 1286 ms (% op) | B4 prefill 4096 ms (% op) | B4 prefill 1048 ms (% op) | B1 decode ms (% op) | B4 decode ms (% op) |",
"|---|---:|---:|---:|---:|---:|"]
for label,key in [
    ("Weight/setup","operator_prepare"),("Short convolution","operator_short_conv"),
    ("Gate and beta","operator_gate_beta"),("KDA recurrence","operator_recurrence"),
    ("Gated RMSNorm","operator_gated_norm"),("Entry/return and temporary cleanup (unattributed)","operator_dispatch_other")
]:
    lines.append("| "+label+" | "+" | ".join(cell(g,key,"operator") for g in order)+" |")
lines += ["","## MoE detail","",
"| Component | B1 prefill 1286 ms (% MoE) | B4 prefill 4096 ms (% MoE) | B4 prefill 1048 ms (% MoE) | B1 decode ms (% MoE) | B4 decode ms (% MoE) |",
"|---|---:|---:|---:|---:|---:|"]
for label,key in [
    ("Shared experts","moe_shared_experts"),("Router projection","moe_router_projection"),
    ("Top-k routing","moe_routing_topk"),("Routed experts","moe_routed_experts"),
    ("Other MoE work","moe_other")
]:
    lines.append("| "+label+" | "+" | ".join(cell(g,key,"moe") for g in order)+" |")
lines += ["",
"Timing boundaries: layer total is `KimiDecoderLayer.forward`; KDA attention is `KimiDeltaAttention.forward`; the unified op is one `torch.ops.kda_unified_cpu_v2.forward` call. C++ phase clocks measure internal stages, while the operator wall clock also contains PyTorch dispatch and return. The exact launch command, model revision, image digest, output hashes, raw traces and per-repetition values are retained in this result directory. Source hashes are in status.json; the source files are under research/kda_system/short_conv_support_20261127/unified_operator_20261128.",
""]
(OUT/"PROFILE.md").write_text("\n".join(lines))
print("UNIFIED_LAYER_PROFILE_ANALYSIS_COMPLETE",len(measured),list(profile),flush=True)
