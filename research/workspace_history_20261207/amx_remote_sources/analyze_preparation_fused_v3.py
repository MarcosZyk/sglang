"""Recompute every paired result from frozen five-arm raw calls; no Torch."""
from pathlib import Path
import argparse,hashlib,json,math,os,statistics
ROOT=Path("/workspace")
ARMS=["reference_A","reference_B","inplace","fused_v2","fused_v3"]
METRICS=["preparation_ns","result_release_ns","preparation_release_ns","cycle_ns"]
COUNTERS=["window_minor_faults","window_major_faults","window_voluntary_switches"]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def gm(x):return math.exp(statistics.mean(math.log(v) for v in x))
def near(x,y):return math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-12)
def write_new(p,s):
 if p.exists():assert p.read_text()==s,p
 else:p.write_text(s)
def audit(path):
 data=json.loads(path.read_text());planpath=path.with_name("plan_"+path.name)
 plan=json.loads(planpath.read_text())
 assert data["complete"] and data["lifetime_final"] and data["plan"]==plan
 assert plan["frozen_before_timing"] and plan["arms"]==ARMS
 assert plan["windows"]==3 and plan["calls_per_window"]==10
 for rel,h in plan["hashes"].items():assert sha(ROOT/rel)==h,rel
 expected=dict(plan["cases"]);assert len(expected)==len(data["rows"])==4
 assert len({x["name"] for x in data["rows"]})==4
 mapping=plan["mapping"]
 assert len(mapping)==64 and len({r[1] for r in mapping})==64
 assert len({r[2] for r in mapping})==64 and all(r[3]==1 for r in mapping)
 results=[]
 for row in data["rows"]:
  assert row["lengths"]==expected[row["name"]] and row["T"]==sum(row["lengths"])
  assert all(row[k] for k in ["staged_bitwise","fresh_output_ownership","caller_inputs_unchanged","lifetime"])
  raw=row["raw_samples"];assert len(raw)==150
  ids={(x["arm"],x["window"],x["call"]) for x in raw};assert len(ids)==len(raw)
  assert ids=={(a,w,c) for a in ARMS for w in range(3) for c in range(10)}
  assert all(set(o)==set(ARMS) and len(o)==5 for o in row["orders"])
  for x in raw:
   assert x["preparation_release_ns"]==x["preparation_ns"]+x["result_release_ns"]
   assert x["cycle_ns"]==x["predecessor_ns"]+x["preparation_release_ns"]+x["successor_ns"]
   assert all(x[k]>0 for k in METRICS)
  metrics={}
  for m in METRICS:
   ms={a:[statistics.median(x[m]/1e6 for x in raw if x["arm"]==a and x["window"]==w) for w in range(3)] for a in ARMS}
   assert all(all(near(x,y) for x,y in zip(ms[a],row["window_medians_ms"][m][a])) for a in ARMS)
   ref=[(ms["reference_A"][w]+ms["reference_B"][w])/2 for w in range(3)]
   ratios={
    "inplace_vs_reference":[ref[w]/ms["inplace"][w] for w in range(3)],
    "v2_vs_reference":[ref[w]/ms["fused_v2"][w] for w in range(3)],
    "v3_vs_reference":[ref[w]/ms["fused_v3"][w] for w in range(3)],
    "v2_vs_inplace":[ms["inplace"][w]/ms["fused_v2"][w] for w in range(3)],
    "v3_vs_inplace":[ms["inplace"][w]/ms["fused_v3"][w] for w in range(3)],
    "v3_vs_v2":[ms["fused_v2"][w]/ms["fused_v3"][w] for w in range(3)],
    "reference_A_B":[ms["reference_A"][w]/ms["reference_B"][w] for w in range(3)]}
   checks=[
    (ratios["inplace_vs_reference"],row["ratios"][m],"window_ratios","GM"),
    (ratios["v3_vs_reference"],row["fused_ratios"][m],"reference_window_ratios","reference_GM"),
    (ratios["v3_vs_inplace"],row["fused_ratios"][m],"inplace_window_ratios","inplace_GM"),
    (ratios["v3_vs_v2"],row["v2_v3_ratios"][m],"window_ratios","GM")]
   for values,stored,vkey,gkey in checks:
    assert near(gm(values),stored[gkey])
    assert all(near(x,y) for x,y in zip(values,stored[vkey]))
   metrics[m]=dict(window_medians_ms=ms,reference_midpoint_ms=ref,ratios=ratios,
                   geometric_means={k:gm(v) for k,v in ratios.items()})
  resources={}
  for a in ARMS:
   windows=[]
   for w in range(3):
    samples=[x for x in raw if x["arm"]==a and x["window"]==w]
    assert all(all(x[k]==samples[0][k] for x in samples) for k in COUNTERS)
    windows.append(dict(window=w,**{k:samples[0][k] for k in COUNTERS}))
   resources[a]=dict(windows=windows,totals_once_per_window={k:sum(x[k] for x in windows) for k in COUNTERS})
  results.append(dict(name=row["name"],T=row["T"],lengths=row["lengths"],metrics=metrics,
                      resources=resources,orders=row["orders"],raw_calls=len(raw)))
 return dict(rep=plan["rep"],raw_path=str(path.relative_to(ROOT)),raw_sha256=sha(path),
             plan_sha256=sha(planpath),dependencies=plan["hashes"],cases=results,
             total_calls=sum(x["raw_calls"] for x in results))
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--input-dir",default="reports/kda_system/preparation_fused_v3_comparison_20261110")
 p.add_argument("--reps",nargs="+",type=int,default=[1,2]);args=p.parse_args()
 assert Path("/.dockerenv").exists() and os.sched_getaffinity(0)=={30}
 directory=(ROOT/args.input_dir).resolve();assert directory.is_relative_to(ROOT)
 # Completed-file-only CPU30 analysis. Never imports Torch, touches services,
 # acquires the benchmark lock, or modifies raw/frozen artifacts.
 runs=[audit(directory/f"r{rep}.json") for rep in args.reps]
 names={x["name"] for x in runs[0]["cases"]}
 assert all({x["name"] for x in r["cases"]}==names for r in runs)
 combined=[]
 for name in sorted(names):
  cases=[next(x for x in r["cases"] if x["name"]==name) for r in runs]
  assert all((x["T"],x["lengths"])==(cases[0]["T"],cases[0]["lengths"]) for x in cases)
  metrics={}
  for m in METRICS:
   keys=cases[0]["metrics"][m]["ratios"].keys()
   ratios={k:[v for x in cases for v in x["metrics"][m]["ratios"][k]] for k in keys}
   latency={a:gm([v for x in cases for v in x["metrics"][m]["window_medians_ms"][a]]) for a in ARMS}
   latency["reference_midpoint"]=gm([v for x in cases for v in x["metrics"][m]["reference_midpoint_ms"]])
   metrics[m]=dict(latency_ms=latency,paired_ratios=ratios,
                   GM={k:gm(v) for k,v in ratios.items()},
                   min={k:min(v) for k,v in ratios.items()},
                   max={k:max(v) for k,v in ratios.items()})
  resources={a:{k:sum(x["resources"][a]["totals_once_per_window"][k] for x in cases) for k in COUNTERS} for a in ARMS}
  combined.append(dict(name=name,T=cases[0]["T"],lengths=cases[0]["lengths"],metrics=metrics,
                       resources_total_once_per_window=resources,
                       fresh_process_ratios={str(r["rep"]):c["metrics"]["preparation_ns"]["geometric_means"] for r,c in zip(runs,cases)}))
 oracle=ROOT/"reports/kda_system/fused_gate_v3_20261110/validation.json"
 v=json.loads(oracle.read_text());assert v["passed"] and v["complete"]
 result=dict(complete=True,runs=runs,combined=combined,total_calls=sum(r["total_calls"] for r in runs),
  paired_windows=len(combined)*3*len(runs),
  scope="Fresh-process synthetic gate-producer confirmation at actual A3B dimensions; no trained-model/SLO claim",
  ratio_direction="Named X_vs_Y = latency(Y)/latency(X); values >1 are improvements",
  estimator="GM within-window paired ratios; reference is A/B arithmetic midpoint. Combined results weight each fresh window equally.",
  independent_oracle=dict(cases=len(v["records"]),elements=v["total_elements"],zero_raw_bit_mismatches=True,sha256=sha(oracle)),
  source_hash=sha(Path(__file__)),resource_rule="Deduplicate once per (process,shape,arm,window)",
  limitations=["Synthetic contiguous BF16 inputs; actual noncompact model strides have numerical coverage, not timing here",
   "Original64-thread team and surrounding adds are retained; this is not a full model or an idle trace",
   "V3 differs from V2 only in <=32768-element serial policy; above-threshold differences are implementation/noise observations",
   "Minor faults show demand-page activity, not its latency fraction or cache/DRAM traffic",
   "All signed-zero/NaN equivalence claims come from the separate raw-bit oracle; timed-stage checks used finite synthetic values"])
 lines=["# Fused gate: fresh-process confirmations","",
  f"{len(runs)} fresh processes, {len(combined)} shapes, {result['total_calls']} timed calls and {result['paired_windows']} paired windows. "
  "V2 and V3 share the same exact FP32 arithmetic, fresh output, raw strides, and caller MXCSR handling. "
  "V3 changes only the <=32768-element dispatch policy; normal Torch elementwise kernels use that small-work threshold.",
  "", "Speedup means baseline latency divided by candidate latency. "
  "Each latency below is the geometric mean of fresh-window medians. The strong in-place control owns one output buffer and retains all elementwise passes.",
  "", "| Shape | T | Eager prep ms | In-place prep ms | V2 prep ms | V3 prep ms | V3 / in-place | V3 / V2 |",
  "|---|---:|---:|---:|---:|---:|---:|---:|"]
 for x in combined:
  m=x["metrics"]["preparation_ns"];l=m["latency_ms"]
  lines.append(f"| {x['name']} | {x['T']} | {l['reference_midpoint']:.4f} | {l['inplace']:.4f} | {l['fused_v2']:.4f} | {l['fused_v3']:.4f} | {m['GM']['v3_vs_inplace']:.3f}x | {m['GM']['v3_vs_v2']:.3f}x |")
 lines+=["", "| Shape | V2 / in-place prep | V3 / in-place prep+release | V3 / in-place cycle | V3 / V2 cycle | A/B prep GM |",
          "|---|---:|---:|---:|---:|---:|"]
 for x in combined:
  lines.append(f"| {x['name']} | {x['metrics']['preparation_ns']['GM']['v2_vs_inplace']:.3f}x | {x['metrics']['preparation_release_ns']['GM']['v3_vs_inplace']:.3f}x | {x['metrics']['cycle_ns']['GM']['v3_vs_inplace']:.3f}x | {x['metrics']['cycle_ns']['GM']['v3_vs_v2']:.3f}x | {x['metrics']['preparation_ns']['GM']['reference_A_B']:.3f}x |")
 lines+=["", "All ratios, including regressions and mixed windows, remain in analysis.json. "
  "The T4 V2 regression is retained as the policy counterfactual. Above the threshold, V3 executes V2's path, "
  "so small or mixed V2/V3 differences at prefill sizes are not interpreted as an additional optimization.",
  "", "| Shape | Eager minor faults/call | In-place minor faults/call | V2 minor faults/call | V3 minor faults/call |",
          "|---|---:|---:|---:|---:|"]
 denom=3*10*len(runs)
 for x in combined:
  c=x["resources_total_once_per_window"]
  eager=(c["reference_A"]["window_minor_faults"]+c["reference_B"]["window_minor_faults"])/(2*denom)
  numbers=[c[a]["window_minor_faults"]/denom for a in ["inplace","fused_v2","fused_v3"]]
  lines.append(f"| {x['name']} | {eager:.2f} | {numbers[0]:.2f} | {numbers[1]:.2f} | {numbers[2]:.2f} |")
 lines+=["", "Preparation directly clocks the function return, including intermediate frees. Preparation+release also clocks returned-output deletion. "
  "Cycle directly includes predecessor and successor adds on the unchanged64-thread team. Release-only ratios are retained for audit, "
  "but submicrosecond release clocks are not presented as kernel gains.",
  "", "Fault counters are counted once per window. A64MiB FP32 gate contains16,384 4KiB pages; counts consistent with five versus one "
  "large materialization strengthen the motivation to inspect the producer/consumer boundary, while the counters do not allocate a measured "
  "fraction of latency to page faults or prove a cache explanation.",
  "", "Independent numerical coverage:24 cases,28,545,024 FP32 elements, zero raw-bit mismatches, including signed zeros, NaNs, extreme finite "
  "inputs, storage offsets, noncompact and channel-strided inputs, and threshold boundary sizes. "
  "This experiment is a producer microbenchmark with beta/metadata and controlled surrounding adds; model impact is evaluated separately.",
  "", "Raw data and plan hashes, process-level results, all paired windows and deduplicated counters are in analysis.json.", ""]
 write_new(directory/"analysis.json",json.dumps(result,indent=2)+"\n")
 write_new(directory/"REPORT.md","\n".join(lines))
 print(json.dumps(dict(complete=True,total_calls=result["total_calls"],paired_windows=result["paired_windows"],
                       ratios={x["name"]:x["metrics"]["preparation_ns"]["GM"] for x in combined},
                       report=str((directory/"REPORT.md").relative_to(ROOT)))))
if __name__=="__main__":main()
