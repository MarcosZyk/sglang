"""Analyze paired A3B four-arm KDA graph diagnostic; run inside Docker."""
from pathlib import Path
from collections import defaultdict
import datetime
import hashlib
import json
import math
import os
import statistics

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
CASE_ID = os.environ.get("AMX_JOINT_CASE", "M_B4_equal")
assert CASE_ID in ("M_B4_equal", "M_B1")
DEST = ROOT / f"reports/kda_system/short_conv_support_20261127/graph_joint_{CASE_ID}_v1"
status = json.loads((DEST / "status.json").read_text())
manifest = json.loads((DEST / "profile_manifest.json").read_text())
assert status["complete"] and manifest["complete"]
assert len(status["rows"]) == 15
assert len(status["validation"]["checks"]) == 3
assert status["validation"]["candidate_geometry_matched_reps"] == 3

METRICS = (
    "prefill-kernel", "prefill-KDA-layer", "e2e-prefill",
    "decode-kernel", "decode-KDA-layer", "e2e-decode", "e2e-total"
)
STAGES = ("short_conv", "gate_beta_prepare", "recurrence_core", "backend_residual", "backend_graph")
LABELS = ("reference_A", "reference_B", "gate_only", "core_only", "joint")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def ms(records, key):
    return sum(row.get(key, 0) for row in records) / 1e6

def phase_clock(records):
    conv = ms(records, "conv_prefill_ns") + ms(records, "conv_decode_ns")
    prepare = ms(records, "layer1_prepare_ns")
    core = ms(records, "layer1_core_ns")
    graph = ms(records, "radix_attention_ns")
    residual = graph - conv - prepare - core
    layer = ms(records, "layer1_ns")
    assert min(conv,prepare,core,graph,layer) > 0
    assert residual > -0.25, residual
    assert layer > graph
    return dict(forwards=len(records), tokens=sum(r["tokens"] for r in records),
                short_conv=conv, gate_beta_prepare=prepare, recurrence_core=core,
                backend_residual=residual, backend_graph=graph, kda_layer=layer)

def median_request(row):
    ordered = sorted(row["requests"], key=lambda x:x["e2e_ms"])
    middle = ordered[(len(ordered)-1)//2:(len(ordered)+2)//2]
    assert len(middle) in (1,2)
    prefill = statistics.mean(x["ttft_ms"] for x in middle)
    total = statistics.mean(x["e2e_ms"] for x in middle)
    return prefill, total-prefill, total

profile_map = defaultdict(list)
geo_map = defaultdict(list)
for record in read_jsonl(DEST/"profile.jsonl"):
    profile_map[record["measurement"]].append(record)
for record in read_jsonl(DEST/"geometry.jsonl"):
    geo_map[record["measurement"]].append(record)
by_arm = {}
for row in status["rows"]:
    rep,label = row["rep"],row["label"]
    records = profile_map[row["measurement"]]
    geometry = geo_map[row["measurement"]]
    assert len(records) == len(geometry) == (129 if CASE_ID == "M_B4_equal" else 128)
    assert all(x["layer1_calls"] == x["layer1_core_calls"] == 1 for x in records)
    assert all(x["gate_variant"] == ("owned" if label in ("gate_only","joint") else "original") for x in geometry)
    assert all(x["gate_prepare_calls"] == 20 for x in geometry)
    assert all(set(x["gate_shapes"]).issubset({
        k for k in x["gate_shapes"] if k.startswith("softplus:")
    }) for x in geometry)
    prefill = phase_clock([x for x in records if x["mode"] == 1])
    decode = phase_clock([x for x in records if x["mode"] == 2])
    e2e_pre,e2e_dec,e2e_total = median_request(row)
    metrics = dict(zip(METRICS,(prefill["recurrence_core"],prefill["kda_layer"],e2e_pre,
                                   decode["recurrence_core"],decode["kda_layer"],e2e_dec,e2e_total)))
    by_arm[(rep,label)] = dict(rep=rep,label=label,phases=dict(prefill=prefill,decode=decode),
                               metrics=metrics,outputs={x["request"]:x["output_sha256"] for x in row["requests"]},
                               measurement=row["measurement"],geometry=geometry)
assert len(by_arm) == 15
for rep in range(3):
    ref = by_arm[(rep,"reference_A")]["outputs"]
    assert ref == by_arm[(rep,"reference_B")]["outputs"]
    assert ref == by_arm[(rep,"gate_only")]["outputs"]
    assert by_arm[(rep,"core_only")]["outputs"] == by_arm[(rep,"joint")]["outputs"]
    for label in LABELS:
        g = by_arm[(rep,label)]["geometry"]
        assert sum(x["mode"]==1 for x in g) == (2 if CASE_ID=="M_B4_equal" else 1)
        assert sum(x["mode"]==2 for x in g) == 127

def pairing(a,b):
    if a == "reference":
        return [
            ((by_arm[(rep,"reference_A")],by_arm[(rep,"reference_B")]),by_arm[(rep,b)])
            for rep in range(3)
        ]
    return [((by_arm[(rep,a)],),by_arm[(rep,b)]) for rep in range(3)]

def value(item, path):
    x=item
    for key in path:
        x=x[key]
    return x

def contrast(a,b,path):
    pairs=pairing(a,b)
    bases=[statistics.mean(value(x,path) for x in refs) for refs,cand in pairs]
    cands=[value(cand,path) for refs,cand in pairs]
    ratios=[x/y for x,y in zip(bases,cands)]
    return dict(baseline_ms=statistics.median(bases),candidate_ms=statistics.median(cands),
                paired_gm=statistics.geometric_mean(ratios),ratio_range=[min(ratios),max(ratios)],
                paired_ratios=ratios,reference_ms=bases,candidate_repetition_ms=cands)

comparisons={
    "reference_to_gate_only":("reference","gate_only"),
    "reference_to_core_only":("reference","core_only"),
    "reference_to_joint":("reference","joint"),
    "gate_only_to_joint":("gate_only","joint"),
    "core_only_to_joint":("core_only","joint"),
}
metrics={}
stages={}
for name,(a,b) in comparisons.items():
    metrics[name]={key:contrast(a,b,("metrics",key)) for key in METRICS}
    stages[name]={phase:{stage:contrast(a,b,("phases",phase,stage)) for stage in STAGES}
                  for phase in ("prefill","decode")}
aa={}
for name,path in [(key,("metrics",key)) for key in METRICS] + [
    (f"{phase}-{stage}",("phases",phase,stage))
    for phase in ("prefill","decode") for stage in STAGES
]:
    a=[value(by_arm[(rep,"reference_A")],path) for rep in range(3)]
    b=[value(by_arm[(rep,"reference_B")],path) for rep in range(3)]
    aa[name]=[abs(x-y)/((x+y)/2) for x,y in zip(a,b)]

warm_geo=[x for x in read_jsonl(DEST/"geometry.jsonl") if x["measurement"].startswith(("warmup","shape_warmup"))]
checks={label:sum(x["gate_bitwise_checks"] for x in warm_geo if x["label"]==label)
        for label in ("gate_only","joint")}
assert min(checks.values()) > 0
candidate_sequence_matches=sum(
    by_arm[(rep,"reference_A")]["outputs"] == by_arm[(rep,"joint")]["outputs"]
    for rep in range(3)
)
receipt=dict(
    complete=True,
    utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    case=CASE_ID, model="Kimi-Linear-48B-A3B-Instruct", layer=1,
    method="One loaded Docker model, three bracketed temporal repetitions; nested Python timers are diagnostic only.",
    validation=dict(status=status["validation"],gate_bitwise_warmup_checks=checks,
                    baseline_gate_only_output_match=True,joint_core_only_output_match=True,
                    joint_baseline_complete_sequence_match_reps=candidate_sequence_matches),
    source={name:sha(DEST/name) for name in ("profile_manifest.json","status.json","profile.jsonl","geometry.jsonl")},
    metrics=metrics,stages=stages,aa_relative_differences=aa,
    arms=[{k:v for k,v in item.items() if k!="geometry"} for item in by_arm.values()]
)
(DEST/"analysis.json").write_text(json.dumps(receipt,indent=2)+"\n")
md=[
    f"# A3B KDA graph four-arm diagnostic: {CASE_ID}",
    "",
    "One Docker model process, three bracketed temporal repetitions, layer 1. All arms use the same direct W4 prefill and interleaved v5 decode convolution, projections and MoE. The gate-only arm keeps the original recurrence; the core-only arm keeps the original gate preparation. The joint arm combines both. Timers are instrumented and do not replace a fresh-process, unprofiled seven-metric serving result.",
    "",
    f"Gate output and beta were byte-identical in {checks['gate_only']+checks['joint']} warmup calls. Gate-only generated sequences equal reference A/B in 3/3 repetitions; joint sequences equal core-only in 3/3. Joint matches full baseline sequences in {candidate_sequence_matches}/3 repetitions.",
    "",
]
main=metrics["reference_to_joint"]
md.extend(["## Seven diagnostic metrics","","| Metric | Reference ms | Joint ms | Paired GM | Range |",
           "|---|---:|---:|---:|---:|"])
for key in METRICS:
    x=main[key]
    md.append(f"| {key} | {x['baseline_ms']:.3f} | {x['candidate_ms']:.3f} | {x['paired_gm']:.3f}× | {x['ratio_range'][0]:.3f}–{x['ratio_range'][1]:.3f}× |")
md.append("")
for phase in ("prefill","decode"):
    md.extend([f"## {phase.capitalize()} backend graph","","| Stage | Reference ms | Gate only ms | Core only ms | Joint ms | Joint paired GM |",
               "|---|---:|---:|---:|---:|---:|"])
    for stage in STAGES:
        base=stages["reference_to_joint"][phase][stage]["baseline_ms"]
        gate=stages["reference_to_gate_only"][phase][stage]["candidate_ms"]
        core=stages["reference_to_core_only"][phase][stage]["candidate_ms"]
        joint=stages["reference_to_joint"][phase][stage]["candidate_ms"]
        gm=stages["reference_to_joint"][phase][stage]["paired_gm"]
        md.append(f"| {stage} | {base:.3f} | {gate:.3f} | {core:.3f} | {joint:.3f} | {gm:.3f}× |")
    for name in ("reference_to_gate_only","reference_to_core_only","reference_to_joint",
                 "gate_only_to_joint","core_only_to_joint"):
        x=stages[name][phase]["backend_graph"]
        md.append(f"- {name}: graph {x['paired_gm']:.3f}×, range {x['ratio_range'][0]:.3f}–{x['ratio_range'][1]:.3f}×.")
    md.append("")
md.extend(["## Limits","","A/B variation, generated token paths and adjacent layer work must be checked before attributing complete-layer or E2E changes. A graph speedup is an observed sum at the RadixLinearAttention boundary; it does not by itself prove a new AMX-specific fusion. Raw data and hashes are in analysis.json and the cohort/profile/geometry records.",""])
(DEST/"SUMMARY.md").write_text("\n".join(md))
print("GRAPH_JOINT_ANALYSIS_COMPLETE",CASE_ID,"gate_checks",checks,"joint baseline sequences",candidate_sequence_matches,flush=True)
