"""Seven-metric fair comparison of GPU-flow CPU port and AMX core; Docker only."""
from pathlib import Path
from collections import defaultdict
import datetime
import hashlib
import json
import statistics

assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
DEST=ROOT/"reports/kda_system/short_conv_support_20261127/graph_joint_fair_v1"
status=json.loads((DEST/"status.json").read_text())
manifest=json.loads((DEST/"manifest.json").read_text())
plan=json.loads((DEST/"plan.json").read_text())
assert status["complete"] and manifest["complete"] and status["validation"]["same_core_outputs_match"]
assert len(status["rows"])==plan["expected_cohorts"]==30
METRICS=("prefill-kernel","prefill-KDA-layer","e2e-prefill",
         "decode-kernel","decode-KDA-layer","e2e-decode","e2e-total")
LABELS=tuple(plan["labels"])
CASES=tuple(x["case_id"] for x in plan["cases"])

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def e2e_median(row):
    requests=sorted(row["requests"],key=lambda x:x["e2e_ms"])
    middle=requests[(len(requests)-1)//2:(len(requests)+2)//2]
    pre=statistics.mean(x["ttft_ms"] for x in middle)
    total=statistics.mean(x["e2e_ms"] for x in middle)
    return pre,total-pre,total

def signature(item):
    return (item["mode"],item["tokens"],item["batch_size"],
            tuple(item.get("seq_lens_cpu",[])),
            tuple(item.get("extend_seq_lens_cpu",[])),
            tuple(item.get("extend_prefix_lens_cpu",[])))

all_geo={}
for rep in range(plan["independent_server_processes"]):
    map_=defaultdict(list)
    for x in read_jsonl(DEST/f"geometry_r{rep}.jsonl"):
        map_[x["measurement"]].append(x)
    all_geo[rep]=map_
rows={(r["rep"],r["case"],r["label"]):r for r in status["rows"]}
assert len(rows)==30
measure={}
for (rep,case,label),cohort in rows.items():
    geometry=all_geo[rep][cohort["measurement"]]
    assert len(geometry)==(129 if case=="M_B4_equal" else 128),(rep,case,label,len(geometry))
    assert all(x["layer1_calls"]==1 and x["kda_calls"]==20 and x["model_ns"]>x["layer1_ns"] for x in geometry)
    assert all(x["gate_prepare_calls"]==20 for x in geometry)
    assert all(set(x["gate_shapes"]) and all(k.startswith("softplus:") for k in x["gate_shapes"])
               for x in geometry)
    expected_policy="adaptive" if label in ("reference_A","reference_B","amx_core") else "alternate"
    assert all(x["gate_policy"]==expected_policy and x["case_id"]==case for x in geometry)
    for x in geometry:
        preferred_owned=case=="M_B4_equal"
        owned=x["mode"]==1 and ((expected_policy=="adaptive" and preferred_owned) or
                                 (expected_policy=="alternate" and not preferred_owned))
        expected_suffix=":owned" if owned else ":original"
        assert all(key.endswith(expected_suffix) for key in x["gate_shapes"]),(rep,case,label,x["mode"])
        assert sum(x["conv_dispatch"].values())==20
        expected_conv="prefill_direct" if x["mode"]==1 else "decode_interleaved_v5"
        assert set(x["conv_dispatch"])=={expected_conv},(rep,case,label,x["conv_dispatch"])
    assert sum(x["mode"]==1 for x in geometry)==(2 if case=="M_B4_equal" else 1)
    assert sum(x["mode"]==2 for x in geometry)==127
    pre,dec,total=e2e_median(cohort)
    phase=lambda mode,key:sum(x[key] for x in geometry if x["mode"]==mode)/1e6
    values=dict(zip(METRICS,(phase(1,"layer1_core_ns"),phase(1,"layer1_ns"),pre,
                             phase(2,"layer1_core_ns"),phase(2,"layer1_ns"),dec,total)))
    values.update(model_prefill=phase(1,"model_ns"),model_decode=phase(2,"model_ns"))
    measure[(rep,case,label)]=dict(metrics=values,
        geometry=[signature(x) for x in geometry],
        outputs={x["request"]:x["output_sha256"] for x in cohort["requests"]},
        measurement=cohort["measurement"])

def contrast(case,base_labels,candidate,valid,key):
    base=[statistics.mean(measure[(rep,case,label)]["metrics"][key] for label in base_labels)
          for rep in valid]
    cand=[measure[(rep,case,candidate)]["metrics"][key] for rep in valid]
    ratios=[x/y for x,y in zip(base,cand)]
    return dict(n=len(valid),baseline_ms=statistics.median(base),candidate_ms=statistics.median(cand),
                paired_gm=statistics.geometric_mean(ratios),range=[min(ratios),max(ratios)],
                ratios=ratios,baseline_per_process_ms=base,candidate_per_process_ms=cand)

cases={}
for case in CASES:
    checks=[]
    for rep in range(3):
        a=measure[(rep,case,"reference_A")]["geometry"]
        same={label:measure[(rep,case,label)]["geometry"]==a for label in LABELS}
        out=measure[(rep,case,"reference_A")]["outputs"]
        checks.append(dict(rep=rep,geometry_match=same,
            baseline_output_match=out==measure[(rep,case,"reference_B")]["outputs"],
            alternate_gate_output_match=out==measure[(rep,case,"alternate_gate")]["outputs"],
            amx_same_core_output_match=measure[(rep,case,"amx_core")]["outputs"]==
                                       measure[(rep,case,"amx_alternate_gate")]["outputs"],
            amx_baseline_matching_requests=sum(
                out[name]==measure[(rep,case,"amx_core")]["outputs"][name] for name in out)))
    valid=[r["rep"] for r in checks if all(r["geometry_match"].values())]
    assert valid,(case,checks)
    fair={key:contrast(case,("reference_A","reference_B"),"amx_core",valid,key) for key in METRICS}
    alternate_gate={key:contrast(case,("alternate_gate",),"reference_A",valid,key) for key in METRICS}
    alternate_core={key:contrast(case,("alternate_gate",),"amx_alternate_gate",valid,key) for key in METRICS}
    model_forward={key:contrast(case,("reference_A","reference_B"),"amx_core",valid,key)
                   for key in ("model_prefill","model_decode")}
    aa={key:[
       abs(measure[(rep,case,"reference_A")]["metrics"][key]-measure[(rep,case,"reference_B")]["metrics"][key])/
       statistics.mean((measure[(rep,case,"reference_A")]["metrics"][key],
                        measure[(rep,case,"reference_B")]["metrics"][key]))
       for rep in valid] for key in METRICS}
    cases[case]=dict(valid_processes=valid,checks=checks,fair_core=fair,
                     alternate_gate_to_selected=alternate_gate,alternate_core=alternate_core,
                     model_forward=model_forward,aa=aa)

warmup_checks={}
for rep in range(3):
    records=read_jsonl(DEST/f"geometry_r{rep}.jsonl")
    for case in CASES:
        key=f"r{rep}:{case}"
        warmup_checks[key]=sum(x["gate_bitwise_checks"] for x in records
                               if x["measurement"].startswith(f"shape_warmup_{case}_r{rep}"))
assert min(warmup_checks.values())>0
result=dict(
    complete=True,
    utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    model="Kimi-Linear-48B-A3B-Instruct",selected_layer=1,
    scope="Two existing workloads only; three independent Docker model processes; unprofiled request timing with layer/core timers.",
    metric_contract="research/kda_system/METRIC_CONTRACT.md",
    comparison="Parameter-tuned competent GPU-flow CPU port vs AMX recurrence, with identical shape-aware gate policy and short convolution.",
    source=dict(
        fixed={name:sha(DEST/name) for name in ("manifest.json","plan.json","status.json","cohorts.jsonl")},
        geometry={f"r{rep}":sha(DEST/f"geometry_r{rep}.jsonl") for rep in range(3)},
        analyzer_sha256=sha(Path(__file__)),
    ),
    validation=dict(gate_bitwise_warmup_checks=warmup_checks,
                    same_core_outputs_match=True,
                    total_main_cohorts=len(status["rows"])),
    cases=cases,
)
(DEST/"analysis.json").write_text(json.dumps(result,indent=2)+"\n")
md=[
    "# A3B fair KDA graph campaign (two existing workloads)",
    "",
    "The main comparison holds optimized W4 convolution and a diagnostic-selected gate policy equal: M_B1 uses original preparation, M_B4_equal uses owned-storage prefill preparation, and all decode uses original preparation. Reference A/B use the parameter-tuned GPU-flow CPU port; the candidate changes only the recurrence core. Alternate-gate arms are engineering ablations.",
    "",
    "Three independent Docker model loads; each case has reference A/candidate/reference B with shape warmups. Absolute times are cross-process medians; speedups are paired within process, then geometric means. This is a two-case subset, not the full five-workload matrix.",
    "",
]
for case in CASES:
    c=cases[case]
    gate_note="original gate" if case=="M_B1" else "owned prefill gate"
    md.extend([f"## {case}","",
       f"Selected common gate policy: {gate_note}.",
       f"Geometry-matched processes: {len(c['valid_processes'])}/3. Same-core generated sequences match in all accepted cells; AMX/core candidate matches baseline generated requests in "+str(sum(x["amx_baseline_matching_requests"] for x in c["checks"]))+"/"+str(len(rows[(0,case,"reference_A")]["requests"])*3)+".",
       "",
       "| Metric | GPU-flow CPU port ms | AMX core ms | Paired GM | Process range | A/B relative range |",
       "|---|---:|---:|---:|---:|---:|"])
    for metric in METRICS:
        r=c["fair_core"][metric]
        aa=c["aa"][metric]
        md.append(f"| {metric} | {r['baseline_ms']:.3f} | {r['candidate_ms']:.3f} | {r['paired_gm']:.3f}× | {r['range'][0]:.3f}–{r['range'][1]:.3f}× | {100*min(aa):.1f}–{100*max(aa):.1f}% |")
    md.extend(["",
      f"Supplemental model forward: prefill {c['model_forward']['model_prefill']['paired_gm']:.3f}× and decode {c['model_forward']['model_decode']['paired_gm']:.3f}×; these exclude scheduler/HTTP and are cumulative forward clocks.",
      f"Alternate gate → selected gate, same GPU-flow core: prefill-layer {c['alternate_gate_to_selected']['prefill-KDA-layer']['paired_gm']:.3f}×; e2e-prefill {c['alternate_gate_to_selected']['e2e-prefill']['paired_gm']:.3f}×.",
      f"Alternate-gate port → alternate-gate AMX core: prefill-kernel {c['alternate_core']['prefill-kernel']['paired_gm']:.3f}×, prefill-layer {c['alternate_core']['prefill-KDA-layer']['paired_gm']:.3f}×.",
      ""])
md.extend(["## Interpretation","","The gate materialization policy is common baseline engineering. The primary comparison isolates the recurrence design under the same selected gate policy. Generated-token differences across recurrence cores can change later MoE and E2E paths, so layer/E2E contrasts are observations rather than a pure core attribution. No GPU-device timing was performed; CPU proportions cannot establish equality to a GPU layer distribution.",""])
(DEST/"SUMMARY.md").write_text("\n".join(md))
print("JOINT_CAMPAIGN_ANALYSIS_COMPLETE",json.dumps({case:cases[case]["valid_processes"] for case in CASES}),flush=True)
