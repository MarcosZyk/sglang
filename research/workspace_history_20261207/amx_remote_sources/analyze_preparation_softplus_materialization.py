"""Independent actual-softplus materialization analysis; no Torch or timing."""
from pathlib import Path
import hashlib,json,math,os,statistics
ROOT=Path("/workspace")
OUT=ROOT/"reports/kda_system/preparation_softplus_materialization_20261110"
ARMS=["reference_A","reference_B","inplace"]
METRICS=["preparation_ns","result_release_ns","preparation_release_ns","cycle_ns"]
COUNTERS=["window_minor_faults","window_major_faults","window_voluntary_switches"]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def gm(xs):return math.exp(statistics.mean(math.log(x) for x in xs))
def close(a,b):return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)
def write_new(p,s):
 if p.exists():assert p.read_text()==s,p
 else:p.write_text(s)
def main():
 assert Path("/.dockerenv").exists() and os.sched_getaffinity(0)=={30}
 oracle_path=OUT/"BYTE_ORACLE.json";oracle=json.loads(oracle_path.read_text())
 assert oracle["complete"] and oracle["passed"] and oracle["gate_branch"]=="unbounded_softplus"
 runs=[];total=0
 for rep in range(3):
  rawpath=OUT/f"r{rep}.json";planpath=OUT/f"plan_r{rep}.json"
  d=json.loads(rawpath.read_text());plan=json.loads(planpath.read_text())
  assert d["complete"] and d["lifetime_final"] and d["plan"]==plan
  assert plan["frozen_before_timing"] and plan["arms"]==ARMS
  assert plan["gate_branch"]=="unbounded_softplus" and plan["lower_bound"] is None
  assert plan["baseline_gate_full_size_materializations"]==4 and plan["inplace_gate_full_size_materializations"]==1
  for path,h in plan["hashes"].items():assert sha(ROOT/path)==h,path
  assert plan["hashes"]["research/kda_system/preparation_softplus_materialization_worker.py"]==oracle["hashes"]["research/kda_system/preparation_softplus_materialization_worker.py"]
  expected=dict(plan["cases"]);assert len(d["rows"])==len(expected)==4
  assert len({r["name"] for r in d["rows"]})==4
  mapping=plan["mapping"]
  assert len(mapping)==64 and len({r[1] for r in mapping})==64 and len({r[2] for r in mapping})==64 and all(r[3]==1 for r in mapping)
  cases=[]
  for row in d["rows"]:
   assert row["lengths"]==expected[row["name"]] and row["T"]==sum(row["lengths"])
   assert all(row[k] for k in ["staged_bitwise","fresh_output_ownership","caller_inputs_unchanged","lifetime"])
   raw=row["raw_samples"];assert len(raw)==90
   ids={(x["arm"],x["window"],x["call"]) for x in raw};assert len(ids)==90
   assert ids=={(a,w,c) for a in ARMS for w in range(3) for c in range(10)}
   assert all(set(order)==set(ARMS) and len(order)==3 for order in row["orders"])
   for x in raw:
    assert x["preparation_release_ns"]==x["preparation_ns"]+x["result_release_ns"]
    assert x["cycle_ns"]==sum(x[k] for k in ["predecessor_ns","preparation_ns","result_release_ns","successor_ns"])
    assert all(x[k]>0 for k in METRICS)
   metrics={}
   for m in METRICS:
    ms={a:[statistics.median(x[m]/1e6 for x in raw if x["arm"]==a and x["window"]==w) for w in range(3)] for a in ARMS}
    assert all(all(close(a,b) for a,b in zip(ms[arm],row["window_medians_ms"][m][arm])) for arm in ARMS)
    ref=[(ms["reference_A"][w]+ms["reference_B"][w])/2 for w in range(3)]
    ratios=[ref[w]/ms["inplace"][w] for w in range(3)]
    aa=[ms["reference_A"][w]/ms["reference_B"][w] for w in range(3)]
    assert close(gm(ratios),row["ratios"][m]["GM"])
    assert all(close(a,b) for a,b in zip(ratios,row["ratios"][m]["window_ratios"]))
    metrics[m]=dict(window_medians_ms=ms,reference_midpoint_ms=ref,paired_ratios=ratios,
      GM=gm(ratios),reference_A_B_ratios=aa,reference_A_B_GM=gm(aa),
      beats_both=sum(ms["inplace"][w]<min(ms["reference_A"][w],ms["reference_B"][w]) for w in range(3)))
   resources={}
   for arm in ARMS:
    windows=[]
    for w in range(3):
     samples=[x for x in raw if x["arm"]==arm and x["window"]==w]
     assert all(all(x[k]==samples[0][k] for x in samples) for k in COUNTERS)
     windows.append(dict(window=w,**{k:samples[0][k] for k in COUNTERS}))
    resources[arm]=dict(windows=windows,totals_once_per_window={k:sum(x[k] for x in windows) for k in COUNTERS})
   total+=len(raw)
   cases.append(dict(name=row["name"],T=row["T"],lengths=row["lengths"],metrics=metrics,
                     resources=resources,orders=row["orders"]))
  runs.append(dict(rep=rep,raw_sha256=sha(rawpath),plan_sha256=sha(planpath),source_hashes=plan["hashes"],cases=cases))
 combined=[]
 for name in sorted(c["name"] for c in runs[0]["cases"]):
  cases=[next(c for c in r["cases"] if c["name"]==name) for r in runs]
  assert all((c["T"],c["lengths"])==(cases[0]["T"],cases[0]["lengths"]) for c in cases)
  metrics={}
  for m in METRICS:
   refs=[v for c in cases for v in c["metrics"][m]["reference_midpoint_ms"]]
   cand=[v for c in cases for v in c["metrics"][m]["window_medians_ms"]["inplace"]]
   ratios=[v for c in cases for v in c["metrics"][m]["paired_ratios"]]
   aa=[v for c in cases for v in c["metrics"][m]["reference_A_B_ratios"]]
   metrics[m]=dict(reference_ms=gm(refs),ownedout_ms=gm(cand),GM=gm(ratios),
    process_GMs=[c["metrics"][m]["GM"] for c in cases],paired_window_ratios=ratios,
    min_ratio=min(ratios),max_ratio=max(ratios),windows_below_one=sum(v<1 for v in ratios),
    beats_both=sum(c["metrics"][m]["beats_both"] for c in cases),
    reference_A_B_GM=gm(aa),reference_A_B_window_ratios=aa)
  resources={a:{k:sum(c["resources"][a]["totals_once_per_window"][k] for c in cases) for k in COUNTERS} for a in ARMS}
  combined.append(dict(name=name,T=cases[0]["T"],lengths=cases[0]["lengths"],metrics=metrics,
                       resources_total_once_per_window=resources))
 result=dict(complete=True,processes=3,timed_calls=total,paired_windows=36,runs=runs,combined=combined,
  gate_branch="unbounded_softplus",lower_bound=None,raw_gate_layout="BF16[T,4096]",
  scope="Actual A3B activation formula on synthetic raw gates at actual dimensions; preparation-only controlled context, model transfer separate",
  estimator="Arithmetic referenceA/B midpoint within window; GM paired windows with equal process/window weight. Latency is GM of window medians.",
  representation_counts=dict(reference_full_FP32_materializations=4,ownedout=1),
  same_operations=["cast","bias add","softplus","literal negative-factor times gate"],
  direct_boundaries=["prepare function return including intermediate frees","returned tuple release","prepare+release","predecessor/prepare/release/successor cycle"],
  resource_rule="Each arm/window counter is counted once; duplicated per-call fields are not summed",
  byte_oracle=dict(cases=len(oracle["records"]),elements=oracle["total_elements"],mismatches=0,sha256=sha(oracle_path)),
  analyzer_sha256=sha(Path(__file__)),
  limitations=["Synthetic contiguous model-flat input, not captured trained-model operands",
   "Surrounding64-thread adds are a controlled context, not a complete model or model-idle trace",
   "Four passes remain; materialization reuse is not one-pass fusion",
   "Faults/counters do not measure cache/DRAM traffic or a latency fraction",
   "Safe-gate sigmoid controls are separate and not pooled"])
 lines=["# Actual softplus gate: owned-storage control","",
  "Three fresh processes,1,080 timed calls and36 paired windows evaluate the actual A3B unbounded activation "
  "-exp(A_log)*softplus(raw+bias). The A/A reference creates four full FP32 gate materializations; "
  "ownedout uses newly cast storage with in-place bias add,softplus.out and literal torch.mul(negative_factor,gate,out=gate). "
  "It retains the operations and their floating-point order, with untouched inputs and one fresh returned output.",
  "", "The independent byte oracle validates29 cases/1,736,704 elements, including BF16/FP32 model-flat shapes, "
  "offset/noncompact/channel-strided/expanded inputs, all65,536 BF16 patterns, signedzeros and NaN/Inf/extreme values. "
  "All valid timed source/plan hashes and original64-worker lifetime checks pass.",
  "", "Speedup is reference latency divided by ownedout latency, paired within each window. "
  "Displayed latencies are geometric means of window medians, so their quotient equals the combined paired GM.",
  "", "| Shape | T | Reference prep ms | Ownedout prep ms | Prep speedup | Prep+release | Complete cycle | Prep beats both A/A |",
  "|---|---:|---:|---:|---:|---:|---:|---:|"]
 for c in combined:
  p=c["metrics"]["preparation_ns"]
  lines.append(f"| {c['name']} | {c['T']} | {p['reference_ms']:.4f} | {p['ownedout_ms']:.4f} | {p['GM']:.3f}x | {c['metrics']['preparation_release_ns']['GM']:.3f}x | {c['metrics']['cycle_ns']['GM']:.3f}x | {p['beats_both']}/9 |")
 lines+=["", "| Shape | Three fresh prep GMs | Cycle windows below1 | Cycle window range | Prep A/B GM |",
          "|---|---|---:|---|---:|"]
 for c in combined:
  p=c["metrics"]["preparation_ns"];cy=c["metrics"]["cycle_ns"]
  lines.append(f"| {c['name']} | {' / '.join(f'{v:.3f}x' for v in p['process_GMs'])} | {cy['windows_below_one']}/9 | {cy['min_ratio']:.3f}–{cy['max_ratio']:.3f}x | {p['reference_A_B_GM']:.3f}x |")
 lines+=["", "| Shape | Eager minor faults/call | Ownedout minor faults/call | Major faults |",
          "|---|---:|---:|---:|"]
 for c in combined:
  res=c["resources_total_once_per_window"]
  eager=(res["reference_A"]["window_minor_faults"]+res["reference_B"]["window_minor_faults"])/180
  cand=res["inplace"]["window_minor_faults"]/90
  major=sum(v["window_major_faults"] for v in res.values())
  lines.append(f"| {c['name']} | {eager:.2f} | {cand:.2f} | {major} |")
 lines+=["", "Preparation directly includes function-return cleanup of intermediates. Preparation+release also clocks the returned output "
  "tuple's deletion. The complete cycle directly adds both surrounding Torch operations; it is not reconstructed by adding medians. "
  "All small/mixed/negative windows remain in analysis.json, including T4.",
  "", "This controlled intervention measures owned-storage materialization reuse on the actual softplus branch. "
  "It neither transfers bounded-sigmoid producer ratios to A3B nor establishes a trained-model improvement. "
  "The separately gated v10 model experiment must attest the branch, materialization and core selection before accepting main timing.",
  "", "Resource counts are deduplicated once per (process,shape,arm,window). Minor faults can explain why representation lifetime "
  "needs investigation; they do not assign a measured latency fraction to allocator calls, first touch or cache traffic.", ""]
 write_new(OUT/"analysis.json",json.dumps(result,indent=2)+"\n")
 write_new(OUT/"REPORT.md","\n".join(lines))
 print(json.dumps(dict(complete=True,calls=total,windows=36,
  ratios={c["name"]:{m:c["metrics"][m]["GM"] for m in ["preparation_ns","preparation_release_ns","cycle_ns"]} for c in combined},
  report=str((OUT/"REPORT.md").relative_to(ROOT)))))
if __name__=="__main__":main()
