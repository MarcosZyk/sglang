"""Aggregate independent-process paired fusion benchmarks and serving runs."""
from pathlib import Path
import datetime
import json
import math
import statistics

assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
HERE=Path("/workspace/reports/kda_system/cooperative_head_20261130/fused_gate_20261201")
median=statistics.median
gm=lambda xs:math.exp(statistics.mean(math.log(x) for x in xs))
micro_files=[HERE/f"bench_seed_{s}.json" for s in (3201,3202,3203)]
micro=[]
for path in micro_files:
    d=json.loads(path.read_text())
    assert d["complete"] and d["length"]==4096 and d["heads"]==32
    rounds=d["rounds"]
    def r(name):
        return [v["ms"][name] for v in rounds]
    base=[(a+b)/2 for a,b in zip(r("F1a"),r("F1b"))]
    row={
        "seed":d["seed"],"samples":len(rounds),
        "ms":{k:median(r(k)) for k in ("F0","F1a","F1b","F2","F3","F4")},
        "F1_baseline_ms":median(base),
        "F1_over_F3":median([a/b for a,b in zip(base,r("F3"))]),
        "F0_over_F3":median([a/b for a,b in zip(r("F0"),r("F3"))]),
        "F0_over_F2":median([a/b for a,b in zip(r("F0"),r("F2"))]),
        "F1_AA":median([a/b for a,b in zip(r("F1a"),r("F1b"))]),
        "F1_AA_abs_percent":median([abs(a/b-1)*100 for a,b in zip(r("F1a"),r("F1b"))]),
        "correctness":d["correctness"],
    }
    micro.append(row)
full_files=[HERE/f"full_bench_seed_{s}.json" for s in (3501,3502,3503)]
full=[]
if all(p.exists() for p in full_files):
    for path in full_files:
        d=json.loads(path.read_text())
        assert d["complete"] and d["length"]==4096 and d["heads"]==32
        full.append({"seed":d["seed"],"samples":len(d["rounds"]),
                     "baseline_ms":d["baseline_ms"],"candidate_ms":d["candidate_ms"],
                     "paired_speedup":d["paired_speedup"],"AA":d["AA"],
                     "AA_abs_percent":d["AA_abs_percent"],
                     "correctness":d["correctness"]})
result={
    "complete":True,
    "utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "boundary":"post-convolution Q/K/V plus raw gate/beta -> core output plus updated state",
    "micro_processes":micro,
    "micro_summary":{
        "F1_baseline_ms":median([x["F1_baseline_ms"] for x in micro]),
        "F3_candidate_ms":median([x["ms"]["F3"] for x in micro]),
        "F1_over_F3_gm":gm([x["F1_over_F3"] for x in micro]),
        "F1_over_F3_range":[min(x["F1_over_F3"] for x in micro),
                            max(x["F1_over_F3"] for x in micro)],
        "F0_over_F3_gm":gm([x["F0_over_F3"] for x in micro]),
        "F0_over_F2_gm":gm([x["F0_over_F2"] for x in micro]),
        "F1_AA_range":[min(x["F1_AA"] for x in micro),
                       max(x["F1_AA"] for x in micro)],
    }
}
if full:
    result["full_operator_replay_processes"]=full
    result["full_operator_replay_summary"]={
        "baseline_ms":median([x["baseline_ms"] for x in full]),
        "candidate_ms":median([x["candidate_ms"] for x in full]),
        "speedup_gm":gm([x["paired_speedup"] for x in full]),
        "speedup_range":[min(x["paired_speedup"] for x in full),
                         max(x["paired_speedup"] for x in full)],
        "AA_abs_percent_range":[min(x["AA_abs_percent"] for x in full),
                                max(x["AA_abs_percent"] for x in full)],
        "note":"Offline replay has different input and NUMA cache state from live serving; absolute ms are not serving latencies.",
    }
serving_files=[]
for seed in (3401,3403,3407):
    matches=sorted(HERE.glob(f"serving_seed_{seed}_*/status.json"))
    if matches:
        serving_files.append(matches[-1])
if len(serving_files)==3 and all(json.loads(p.read_text()).get("complete") for p in serving_files):
    metric_map={
        "prefill-full-KDA-operator":("coverage","prefill_operator_ms"),
        "prefill-KDA-layer":("coverage","prefill_layer_ms"),
        "e2e-prefill":("rows","ttft_ms"),
        "decode-full-KDA-operator":("coverage","decode_operator_ms"),
        "decode-KDA-layer":("coverage","decode_layer_ms"),
        "e2e-decode":("rows","decode_ms"),
        "e2e-total":("rows","total_ms"),
    }
    processes=[]
    for path in serving_files:
        d=json.loads(path.read_text())
        rows={r["variant"]:r for r in d["rows"]}
        cov=d["coverage"]
        assert d["complete"] and all(d["output_parity"].values())
        assert all(cov[v]["prefill_layer_calls"]==1 and
                   cov[v]["prefill_tokens"]==[4096] for v in cov)
        metrics={}
        for metric,(source,key) in metric_map.items():
            arr=cov if source=="coverage" else rows
            baseline=(arr["team_a"][key]+arr["team_b"][key])/2
            candidate=arr["fused"][key]
            metrics[metric]={
                "baseline_ms":baseline,"candidate_ms":candidate,
                "speedup":baseline/candidate,
                "AA":arr["team_a"][key]/arr["team_b"][key],
            }
        processes.append({"seed":d["seed"],"path":str(path),
                          "metrics":metrics,"coverage":cov,
                          "output_parity":d["output_parity"]})
    summary={}
    for metric in metric_map:
        items=[x["metrics"][metric] for x in processes]
        summary[metric]={
            "baseline_ms":median([x["baseline_ms"] for x in items]),
            "candidate_ms":median([x["candidate_ms"] for x in items]),
            "speedup_gm":gm([x["speedup"] for x in items]),
            "speedup_range":[min(x["speedup"] for x in items),
                             max(x["speedup"] for x in items)],
            "AA_range":[min(x["AA"] for x in items),max(x["AA"] for x in items)],
            "processes":3,
        }
    result["serving_processes"]=processes
    result["seven_metric_summary"]={
        "prefill-kernel":None,
        "prefill-KDA-layer":summary["prefill-KDA-layer"],
        "e2e-prefill":summary["e2e-prefill"],
        "decode-kernel":None,
        "decode-KDA-layer":summary["decode-KDA-layer"],
        "e2e-decode":summary["e2e-decode"],
        "e2e-total":summary["e2e-total"],
    }
    result["supplementary_serving_summary"]={
        "prefill-full-KDA-operator":summary["prefill-full-KDA-operator"],
        "decode-full-KDA-operator":summary["decode-full-KDA-operator"],
    }
    result["seven_metric_note"]="Core-only timing excludes gate by contract; fusion changes that boundary. Raw-gate-to-core paired microbenchmark is reported separately."
(HERE/"aggregate.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
print("FUSED_GATE_AGGREGATE_COMPLETE",json.dumps(result["micro_summary"]),
      json.dumps(result.get("full_operator_replay_summary")),
      json.dumps(result.get("seven_metric_summary")),flush=True)
