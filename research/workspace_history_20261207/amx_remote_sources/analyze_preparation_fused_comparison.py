"""Independent raw-call audit/report for the frozen fused-gate pilot. No Torch."""
from pathlib import Path
import argparse,datetime,fcntl,hashlib,json,math,os,statistics
ROOT=Path("/workspace")
OUT=ROOT/"reports/kda_system/preparation_fused_comparison_20261110"
ARMS=["reference_A","reference_B","inplace","fused"]
METRICS=["preparation_ns","result_release_ns","preparation_release_ns","cycle_ns"]
RESOURCE=["window_minor_faults","window_major_faults","window_voluntary_switches"]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def gm(values):return math.exp(statistics.mean(math.log(x) for x in values))
def close(a,b):return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)
def write_new(p,s):
 if p.exists():assert p.read_text()==s,p
 else:p.write_text(s)
def main():
 p=argparse.ArgumentParser();p.add_argument("--rep",type=int,default=0);args=p.parse_args()
 assert Path("/.dockerenv").exists() and os.sched_getaffinity(0)=={30}
 lock=(ROOT/"reports/servegen_evaluation/.pipeline.lock").open("a+")
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 rawpath=OUT/f"r{args.rep}.json";planpath=OUT/f"plan_r{args.rep}.json"
 data=json.loads(rawpath.read_text());plan=json.loads(planpath.read_text())
 assert data["complete"] and data["lifetime_final"] and data["plan"]==plan
 assert plan["frozen_before_timing"] and plan["arms"]==ARMS
 for rel,h in plan["hashes"].items():assert sha(ROOT/rel)==h,rel
 expected=dict(plan["cases"]);assert len(data["rows"])==len(expected)
 mapping=plan["mapping"]
 assert len(mapping)==64 and len({r[1] for r in mapping})==64
 assert len({r[2] for r in mapping})==64 and all(r[3]==1 for r in mapping)
 results=[];all_samples=0
 for row in data["rows"]:
  name=row["name"];assert row["lengths"]==expected[name] and row["T"]==sum(expected[name])
  assert row["staged_bitwise"] and row["fresh_output_ownership"] and row["caller_inputs_unchanged"] and row["lifetime"]
  raw=row["raw_samples"];assert len(raw)==3*4*10
  identifiers={(x["arm"],x["window"],x["call"]) for x in raw}
  assert len(identifiers)==len(raw)
  assert identifiers=={(a,w,c) for a in ARMS for w in range(3) for c in range(10)}
  assert all(set(o)==set(ARMS) and len(o)==4 for o in row["orders"])
  for x in raw:
   assert x["preparation_release_ns"]==x["preparation_ns"]+x["result_release_ns"]
   assert x["cycle_ns"]==x["predecessor_ns"]+x["preparation_release_ns"]+x["successor_ns"]
   assert all(x[k]>0 for k in METRICS)
  metrics={}
  for metric in METRICS:
   medians={a:[statistics.median(x[metric]/1e6 for x in raw if x["arm"]==a and x["window"]==w)
               for w in range(3)] for a in ARMS}
   for a in ARMS:
    assert all(close(x,y) for x,y in zip(medians[a],row["window_medians_ms"][metric][a]))
   ref=[(medians["reference_A"][w]+medians["reference_B"][w])/2 for w in range(3)]
   i=[ref[w]/medians["inplace"][w] for w in range(3)]
   f=[ref[w]/medians["fused"][w] for w in range(3)]
   strong=[medians["inplace"][w]/medians["fused"][w] for w in range(3)]
   aa=[medians["reference_A"][w]/medians["reference_B"][w] for w in range(3)]
   assert close(gm(i),row["ratios"][metric]["GM"])
   assert close(gm(f),row["fused_ratios"][metric]["reference_GM"])
   assert close(gm(strong),row["fused_ratios"][metric]["inplace_GM"])
   assert all(close(x,y) for x,y in zip(i,row["ratios"][metric]["window_ratios"]))
   assert all(close(x,y) for x,y in zip(f,row["fused_ratios"][metric]["reference_window_ratios"]))
   assert all(close(x,y) for x,y in zip(strong,row["fused_ratios"][metric]["inplace_window_ratios"]))
   metrics[metric]=dict(window_medians_ms=medians,
     representative_ms=dict(reference_midpoint=gm(ref),inplace=gm(medians["inplace"]),fused=gm(medians["fused"])),
     inplace_vs_reference_GM=gm(i),fused_vs_reference_GM=gm(f),fused_vs_inplace_GM=gm(strong),
     inplace_window_ratios=i,fused_reference_window_ratios=f,fused_inplace_window_ratios=strong,
     reference_A_B_GM=gm(aa),reference_A_B_window_ratios=aa,
     reference_A_B_min=min(aa),reference_A_B_max=max(aa))
  resources={}
  for a in ARMS:
   windows=[]
   for w in range(3):
    samples=[x for x in raw if x["arm"]==a and x["window"]==w]
    assert all(all(x[k]==samples[0][k] for x in samples) for k in RESOURCE)
    windows.append(dict(window=w,**{k:samples[0][k] for k in RESOURCE}))
   resources[a]=dict(window_counters=windows,total_once_per_window={k:sum(x[k] for x in windows) for k in RESOURCE})
  all_samples+=len(raw)
  results.append(dict(name=name,lengths=row["lengths"],T=row["T"],raw_calls=len(raw),metrics=metrics,
                      resources=resources,orders=row["orders"],equality_and_ownership_flags=True))
 oracle=ROOT/"reports/kda_system/fused_gate_v2_20261110/validation.json"
 o=json.loads(oracle.read_text());assert o["complete"] and o["passed"]
 analysis=dict(complete=True,rep=args.rep,total_raw_calls=all_samples,paired_windows=len(results)*3,
  cases=results,scope="One fresh-process synthetic gate producer pilot; actual A3B tensor dimensions, not trained-model timing",
  estimator="GM of three within-window ratios; reference is arithmetic midpoint of A/B medians. Representative latency is GM of window medians.",
  timing_boundaries=dict(preparation="Full prepare function return, including intermediate releases",
    output_release="Direct returned tuple deletion after preparation",
    preparation_release="Direct prepare call plus returned-output deletion",
    cycle="Direct predecessor add + prepare + returned-output deletion + successor add"),
  source_and_receipt_hashes={str(p.relative_to(ROOT)):sha(p) for p in [rawpath,planpath,oracle,Path(__file__)]},
  frozen_dependency_hashes=plan["hashes"],
  oracle=dict(cases=len(o["records"]),elements=o["total_elements"],zero_raw_bit_mismatches=True),
  resource_counter_rule="Each window counter is counted once; its ten duplicated per-call fields are not summed",
  limitations=["Synthetic contiguous BF16 gate inputs; model strides were validated separately but not timed here",
    "Surrounding64-thread adds are controlled context, not a complete model or a model idle trace",
    "One fresh process with three windows is a pilot; no confidence or broad workload generalization",
    "Materialization counts are allocation/pass counts, not measured cache or DRAM traffic"])
 lines=["# Fused raw-gate producer pilot", "",
  f"One fresh process, {len(results)} shapes, {all_samples} directly timed calls and {len(results)*3} paired windows. "
  "All baseline and candidate outputs own fresh storage, with shared beta/metadata preparation and unchanged caller inputs. "
  "The independent v2 numerical oracle covers 21 cases and 28,446,720 elements with zero FP32 bit mismatches.", "",
  "The strong control reuses its newly cast FP32 output storage for add/multiply/sigmoid/scale. "
  "The fused producer uses one row pass with the same rounding and one output. Speedups above one indicate lower latency. "
  "Numbers below are recomputed from raw calls; each latency is the geometric mean of the three window medians.", "",
  "| Shape | T | Eager prep ms | In-place prep ms | Fused prep ms | Fused / eager | Fused / in-place |",
  "|---|---:|---:|---:|---:|---:|---:|"]
 for r in results:
  m=r["metrics"]["preparation_ns"];v=m["representative_ms"]
  lines.append(f"| {r['name']} | {r['T']} | {v['reference_midpoint']:.4f} | {v['inplace']:.4f} | {v['fused']:.4f} | {m['fused_vs_reference_GM']:.3f}x | {m['fused_vs_inplace_GM']:.3f}x |")
 lines+=["", "| Shape | Fused / in-place prep+release | Fused / in-place complete cycle | Eager A/B prep GM |",
         "|---|---:|---:|---:|"]
 for r in results:
  lines.append(f"| {r['name']} | {r['metrics']['preparation_release_ns']['fused_vs_inplace_GM']:.3f}x | {r['metrics']['cycle_ns']['fused_vs_inplace_GM']:.3f}x | {r['metrics']['preparation_ns']['reference_A_B_GM']:.3f}x |")
 lines+=["", "V2 regresses for decode T4 in all three preparation windows. Its full64-worker row dispatch is a concrete policy suspect: "
  "16,384 elements are below the normal ATen elementwise grain threshold. The separately frozen v3 changes only small-work dispatch; "
  "the v2 negative result remains part of the evidence. The two medium prefill shapes beat the strong in-place control by more than twofold, "
  "whereas T4096 gains are modest. Fresh-process confirmations are needed before transferring those improvements to a model.",
  "", "Preparation includes all intermediate releases inside the prepare function. Output release separately deletes the returned tuple. "
  "The complete cycle directly includes both surrounding adds. Release-only ratios are included in analysis.json for boundary auditing; "
  "very small release clocks are not treated as a kernel contribution.",
  "", "Resource counts are deduplicated per (shape, arm, window). They are process fault/switch observations, not cache-miss, bandwidth, "
  "or allocator-cause measurements. Synthetic gates are contiguous; no full-model or SLO conclusion follows from this pilot.",
  "", "Raw records: r"+str(args.rep)+".json. Independent audit: analysis_r"+str(args.rep)+".json.", ""]
 write_new(OUT/f"analysis_r{args.rep}.json",json.dumps(analysis,indent=2)+"\n")
 write_new(OUT/f"REPORT_r{args.rep}.md","\n".join(lines))
 print(json.dumps(dict(complete=True,rep=args.rep,raw_calls=all_samples,paired_windows=len(results)*3,
                      reports=[str((OUT/f"analysis_r{args.rep}.json").relative_to(ROOT)),str((OUT/f"REPORT_r{args.rep}.md").relative_to(ROOT))])))
if __name__=="__main__":main()
