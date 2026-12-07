"""Inspect why owned gate changes B1 request time outside the KDA graph; Docker only."""
from pathlib import Path
from collections import defaultdict
import json
import statistics
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
DEST=ROOT/"reports/kda_system/short_conv_support_20261127/graph_joint_M_B1_v1"
profiles=defaultdict(list)
for line in (DEST/"profile.jsonl").read_text().splitlines():
    item=json.loads(line)
    profiles[item["measurement"]].append(item)
status=json.loads((DEST/"status.json").read_text())
assert status["complete"]
fields=("layer1","radix_attention","self_attn","mlp","moe_routed","moe_shared",
        "moe_gate","moe_topk","qkvbfg","output_norm","output_proj",
        "attn_boundary_prepare","attn_boundary_finish","ffn_boundary_prepare",
        "ffn_boundary_finish","conv_prefill","conv_decode","layer1_prepare","layer1_core")
rows={}
for cohort in status["rows"]:
    key=(cohort["rep"],cohort["label"])
    xs=profiles[cohort["measurement"]]
    assert len(xs)==128
    rows[key]={}
    for name,mode in (("prefill",1),("decode",2)):
        selected=[x for x in xs if x["mode"]==mode]
        r={f:sum(x.get(f+"_ns",0) for x in selected)/1e6 for f in fields}
        r["graph_other"]=r["radix_attention"]-r["conv_prefill"]-r["conv_decode"]-r["layer1_prepare"]-r["layer1_core"]
        r["outside_graph_layer"]=r["layer1"]-r["radix_attention"]
        r["ffn_other"]=r["mlp"]-sum(r[f] for f in ("moe_routed","moe_shared","moe_gate","moe_topk"))
        rows[key][name]=r
out={}
for name in ("prefill","decode"):
    out[name]={}
    for label in ("reference_A","reference_B","gate_only","core_only","joint"):
        out[name][label]={f:statistics.median(rows[(rep,label)][name][f] for rep in range(3))
                          for f in rows[(0,label)][name]}
    base={f:statistics.median((rows[(rep,"reference_A")][name][f]+rows[(rep,"reference_B")][name][f])/2
                               for rep in range(3)) for f in rows[(0,"reference_A")][name]}
    out[name]["reference_mid"]=base
    out[name]["gate_only_minus_reference"]={f:out[name]["gate_only"][f]-base[f] for f in base}
    out[name]["joint_minus_core_only"]={f:out[name]["joint"][f]-out[name]["core_only"][f] for f in base}
(DEST/"outside_graph_analysis.json").write_text(json.dumps(out,indent=2)+"\n")
for phase in ("prefill","decode"):
    print("PHASE",phase)
    for f in ("layer1","radix_attention","outside_graph_layer","self_attn","mlp","moe_routed",
              "moe_shared","moe_gate","moe_topk","ffn_other","qkvbfg","output_norm","output_proj",
              "conv_prefill","conv_decode","layer1_prepare","layer1_core","graph_other"):
        print(f,out[phase]["reference_mid"][f],out[phase]["gate_only"][f],out[phase]["gate_only_minus_reference"][f],
              out[phase]["core_only"][f],out[phase]["joint"][f],out[phase]["joint_minus_core_only"][f])
