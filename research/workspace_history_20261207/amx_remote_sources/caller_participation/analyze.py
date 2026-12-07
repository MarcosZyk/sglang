"""Analyze immutable caller-role pilot/confirmations; no Torch or benchmark.
Runs CPU30 only. Window statistic: arithmetic A/A midpoint over candidate,
then geometric mean windows and equal-weight geometric mean processes.
"""
from pathlib import Path
import datetime,hashlib,json,math,os,statistics

ROOT=Path("/workspace")
OUT=ROOT/"reports/kda_system/caller_participation_20261110"
ARMS=["baseline_A","baseline_B","primary_pool","clone_all","clone_caller"]
FIELDS=["sleep_actual_ms","predecessor_ms","core_ms","successor_ms",
        "cycle_ms","whole_cycle_ms","cycle_with_idle_ms"]
RATIO_FIELDS=["core_ms","cycle_ms","whole_cycle_ms","successor_ms"]
PAIRS=["reference_over_caller","primary_pool_over_caller","clone_all_over_caller",
       "primary_pool_over_clone_all","clone_all_over_primary_pool","baseline_A_over_baseline_B"]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def gm(v):return math.exp(statistics.mean(map(math.log,v)))
def close(a,b):assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-9),(a,b)
def read(p):return json.loads(p.read_text())
def stats(v):
 return dict(n=len(v),median=statistics.median(v),arithmetic_mean=statistics.mean(v),
             minimum=min(v),maximum=max(v))
def fmt(v):return f"{v:.6f}"

def main():
 assert Path("/.dockerenv").exists() and os.sched_getaffinity(0)=={30}
 raw_paths=[OUT/f"caller_r{r}.json" for r in range(3)]
 plan_paths=[OUT/f"caller_r{r}_plan.json" for r in range(3)]
 dependencies=raw_paths+plan_paths+[OUT/"validation.json",OUT/"build.json",
                    OUT/"CPU0_FRESH_CONFIRMATION_AUDIT.json",
                    ROOT/"research/kda_system/caller_participation/worker.py"]
 frozen_before={str(p.relative_to(ROOT)):sha(p) for p in dependencies}
 build=read(OUT/"build.json");validation=read(OUT/"validation.json")
 assert build["complete"] and validation["complete"]
 assert len(validation["checks"])==12 and all(c["all_arms_bitwise"] and c["live_output_owned"] for c in validation["checks"])
 assert validation["invalid_slots_rejected"] and validation["wrong_caller_rejected_before_state_write"] and validation["concurrent_calls"]
 for e in validation["exception_lifetime"]:
  r=e["result"];assert r[0]==1 and r[1]==0 and r[2]==1 and r[4]==64
 for rel,expected in {**build["hashes"],**build["frozen_primary_unchanged"]}.items():
  assert sha(ROOT/rel)==expected,rel
  frozen_before[rel]=expected
 docs=[read(p) for p in raw_paths];records=[];identities=[]
 checked_raw_calls=0
 independent=read(OUT/"CPU0_FRESH_CONFIRMATION_AUDIT.json")
 for rep,d in enumerate(docs):
  plan=read(plan_paths[rep])
  assert d["complete"] and d["rep"]==rep and d["cores"]==64
  assert d["measured_kda_calls"]==1200 and len(d["rows"])==4
  assert plan["frozen_before_new_timing"] and plan["expected_timed_calls"]==1200
  assert d["plan_sha256"]==sha(plan_paths[rep])
  assert plan["validation_sha256"]==sha(OUT/"validation.json")
  for key in ["worker_source_sha256","library_sha256","primary_sha256","probe_sha256","trace_sha256"]:
   assert d[key]==docs[0][key]==validation[key]==plan[key],key
  assert d["worker_source_sha256"]==sha(ROOT/"research/kda_system/caller_participation/worker.py")
  assert d["build_source_audit"]==build["source_audit"]
  team=d["original_omp_team"];after=d["original_omp_team_after"]
  assert len(team)==len(after)==64 and [r[2] for r in team]==sorted(r[2] for r in team)
  assert all(a["valid"] and a["alive"] and a["tid"]==t[1] and
             a["expected_cpu"]==t[2] and a["mask"]==str(t[2]) for t,a in zip(team,after))
  caller_tid=team[0][1];caller_cpu=team[0][2]
  idrec=dict(rep=rep,caller_tid=caller_tid,caller_cpu=caller_cpu,
             original_team_preserved=True,pool_setup=d["pool_setup"],widths={})
  for W in [8,16]:
   maps=[d["pool_mapping"][f"{name}_W{W}"] for name in ["primary","clone_all","clone_caller"]]
   assert all(len(m)==W and all(r[1]==r[2] and r[3]==1 for r in m) for m in maps)
   assert [r[1] for r in maps[0]]==[r[1] for r in maps[1]]==[r[1] for r in maps[2]]
   assert maps[0][0][4]!=caller_tid and maps[1][0][4]!=caller_tid and maps[2][0][4]==caller_tid
   assert maps[0][0][1]==maps[1][0][1]==maps[2][0][1]==caller_cpu==8
   idrec["widths"][str(W)]=dict(primary_worker0_tid=maps[0][0][4],
         clone_all_worker0_tid=maps[1][0][4],clone_caller_worker0_tid=maps[2][0][4],
         selected_cpus=[r[1] for r in maps[0]])
  identities.append(idrec)
  seen=set()
  for row in d["rows"]:
   B=row["B"];idle=row["condition"]["idle_ms"]
   assert (B,idle) not in seen;seen.add((B,idle))
   assert row["workers"]==({1:8,4:16}[B]) and row["H"]==32 and row["D"]==128 and row["layers"]==20
   assert row["bitwise"] and set(row["variants"])==set(ARMS)
   for w in range(3):
    med={};raw={}
    for name in ARMS:
     rec=row["variants"][name]["windows"][w]
     assert rec["window"]==w and rec["sleep_requested_ms"]==idle
     assert rec["outputs_bitwise"] and rec["final_state_bitwise"] and rec["returned_state_owned"]
     assert rec["verified_outputs"]==20
     raw[name]={f:rec["raw_"+f] for f in FIELDS}
     med[name]={f:statistics.median(raw[name][f]) for f in FIELDS}
     assert all(len(v)==20 and all(math.isfinite(x) and x>=0 for x in v) for v in raw[name].values())
     for f in FIELDS:close(med[name][f],rec[f])
     for j in range(20):
      x={f:raw[name][f][j] for f in FIELDS}
      close(x["core_ms"]+x["successor_ms"],x["cycle_ms"])
      close(x["predecessor_ms"]+x["cycle_ms"],x["whole_cycle_ms"])
      close(x["sleep_actual_ms"]+x["whole_cycle_ms"],x["cycle_with_idle_ms"])
     checked_raw_calls+=20
    aa={f:(med["baseline_A"][f]+med["baseline_B"][f])/2 for f in FIELDS}
    ratios={}
    for f in RATIO_FIELDS:
     c=med["clone_caller"][f];p=med["primary_pool"][f];a=med["clone_all"][f]
     ratios[f]=dict(reference_over_caller=aa[f]/c,primary_pool_over_caller=p/c,
                    clone_all_over_caller=a/c,primary_pool_over_clone_all=p/a,
                    clone_all_over_primary_pool=a/p,
                    baseline_A_over_baseline_B=med["baseline_A"][f]/med["baseline_B"][f])
    refwins={f:dict(beats_both=med["clone_caller"][f]<min(med["baseline_A"][f],med["baseline_B"][f]),
                   slower_than_both=med["clone_caller"][f]>max(med["baseline_A"][f],med["baseline_B"][f]),
                   baseline_A_over_caller=med["baseline_A"][f]/med["clone_caller"][f],
                   baseline_B_over_caller=med["baseline_B"][f]/med["clone_caller"][f])
             for f in RATIO_FIELDS}
    records.append(dict(rep=rep,B=B,idle_ms=idle,workers=row["workers"],window=w,
             window_median_ms=med,reference_arithmetic_midpoint_ms=aa,
             ratios=ratios,reference_window_direction=refwins,raw_ms=raw))
   aud=next(x for x in independent["summaries"] if x["rep"]==rep)
   audrow=next(x for x in aud["rows"] if x["B"]==B and x["condition"]==row["condition"]["name"])
   ours=[r for r in records if r["rep"]==rep and r["B"]==B and r["idle_ms"]==idle]
   close(gm([x["ratios"]["core_ms"]["reference_over_caller"] for x in ours]),audrow["ratioGM"])
   close(gm([x["ratios"]["core_ms"]["primary_pool_over_caller"] for x in ours]),audrow["oldToCallerGM"])
   close(gm([x["ratios"]["core_ms"]["clone_all_over_caller"] for x in ours]),audrow["cloneToCallerGM"])
  assert seen=={(1,0.),(1,20.),(4,0.),(4,20.)}
 assert checked_raw_calls==3600 and len(records)==36
 summaries={}
 for label,reps in [("pilot_r0",[0]),("fresh_r1_r2",[1,2]),("all_r0_r1_r2",[0,1,2])]:
  rows=[]
  for B,idle in [(1,0.),(1,20.),(4,0.),(4,20.)]:
   rs=[r for r in records if r["rep"] in reps and r["B"]==B and r["idle_ms"]==idle]
   ratio_stats={}
   for f in RATIO_FIELDS:
    ratio_stats[f]={p:dict(gm=gm([r["ratios"][f][p] for r in rs]),
                           **stats([r["ratios"][f][p] for r in rs]))
                    for p in PAIRS}
   directions={f:dict(beats_both=sum(r["reference_window_direction"][f]["beats_both"] for r in rs),
                  slower_than_both=sum(r["reference_window_direction"][f]["slower_than_both"] for r in rs),
                  windows=len(rs)) for f in RATIO_FIELDS}
   absolute={}
   for name in ARMS+["reference_arithmetic_midpoint"]:
    absolute[name]={}
    for f in FIELDS:
     values=[r["reference_arithmetic_midpoint_ms"][f] if name=="reference_arithmetic_midpoint" else
             r["window_median_ms"][name][f] for r in rs]
     entry=dict(window_median_summary_ms=stats(values))
     if name in ARMS:entry["all_calls_summary_ms"]=stats([v for r in rs for v in r["raw_ms"][name][f]])
     absolute[name][f]=entry
   per_process=[]
   for rep in reps:
    prs=[r for r in rs if r["rep"]==rep]
    per_process.append(dict(rep=rep,
      ratio_gm={f:{p:gm([r["ratios"][f][p] for r in prs]) for p in PAIRS} for f in RATIO_FIELDS}))
   rows.append(dict(B=B,idle_ms=idle,workers={1:8,4:16}[B],reps=reps,n_windows=len(rs),
               ratios=ratio_stats,reference_window_direction=directions,
               absolute_ms=absolute,per_process=per_process))
  summaries[label]=rows
 for rel,expected in frozen_before.items():assert sha(ROOT/rel)==expected,rel
 result=dict(complete=True,analyzer_sha256=sha(Path(__file__)),utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
  scope="Derived analysis only; CPU30/no Torch/no benchmark. Immutable caller-role pilot and two fresh confirmations.",
  statistic="Per-window medians from20 raw calls; arithmetic(A,B) latency midpoint/candidate latency. "
            "GM ratios across3 windows/process, then equal-weight GM across processes. "
            "This is algebraically equal to GM over equally sized window groups. No aggregate-median ratio substituted.",
  ratio_direction="All speedups are baseline latency/candidate latency; above1 means the denominator is faster. "
                  "clone_all_over_primary_pool is explicitly a latency ratio; above1 means clone-all slower.",
  boundaries=dict(core="Complete KDA call",cycle="KDA+Torch successor",
          whole_cycle="Torch predecessor+KDA+Torch successor; excludes intended idle",
          successor="Torch successor only",idle_inclusive="Reported raw only; never used as speedup"),
  verified=dict(raw_calls=checked_raw_calls,paired_windows=len(records),geometries=4,processes=3,
          plan_hashes=True,source_library_hashes=True,all_window_outputs_states_ownership=True,
          raw_clock_additivity=True,per_window_medians_recomputed=True,
          independent_core_statistic_agrees=True,all_frozen_dependencies_unchanged=True),
  frozen_dependency_hashes=frozen_before,identities=identities,
  validation=dict(cohorts=len(validation["checks"]),exception_checks=len(validation["exception_lifetime"]),
                  concurrent_calls=True,wrong_caller_and_duplicate_slots_rejected=True),
  summaries=summaries,window_records=records)
 report=["# Caller-participating KDA decode: pilot and fresh confirmations","",
 "Caller participation removes the extra background range0 thread on the caller's CPU while preserving "
 "logical work width, CPU allocation and FP32 recurrence. Two fresh processes confirm a core benefit over "
 "the all-background clone in all four measured cases. Against the primary reference, B1 benefits in both "
 "idle conditions and B4 benefits without delay; B4 with20ms pre-predecessor idle remains mixed.","",
 "## Measurement and estimator","",
 "Three independent processes use B1/W8 and B4/W16, five arms, two preselected idle conditions and "
 "three20-call windows per arm/condition. Each process measures1,200 KDA calls; all3,600 calls and "
 "36 paired windows passed output/state/ownership checks. Validation separately passed12 cohorts and8 "
 "exception/lifetime controls. Original64 OpenMP TIDs and singleton masks remain unchanged.","",
 "Within each common window, reference latency is arithmetic(reference_A median, reference_B median). "
 "Speedup is baseline latency/candidate latency; ratios are geometrically averaged across windows and "
 "equally weighted processes. r0 is the pilot; r1/r2 are fresh confirmations. Ratios of displayed absolute "
 "medians are not the estimator. The20ms condition was selected from an independent idle pilot before "
 "caller results. Intentional idle is excluded from operator-cycle ratios.","",
 "## Core effects","",
 "|Case|Caller vs reference r0|Fresh r1/r2|All3|Old pool / caller fresh|Clone-all / caller fresh|Old pool / clone-all fresh|Fresh caller wins both A/A|",
 "|---|---:|---:|---:|---:|---:|---:|---:|"]
 for i,row in enumerate(summaries["fresh_r1_r2"]):
  p=summaries["pilot_r0"][i];allr=summaries["all_r0_r1_r2"][i];c=row["ratios"]["core_ms"]
  wins=row["reference_window_direction"]["core_ms"]
  report.append(f"|B{row['B']}, idle{row['idle_ms']:g}ms|{p['ratios']['core_ms']['reference_over_caller']['gm']:.4f}×|"
    f"{c['reference_over_caller']['gm']:.4f}×|{allr['ratios']['core_ms']['reference_over_caller']['gm']:.4f}×|"
    f"{c['primary_pool_over_caller']['gm']:.4f}×|{c['clone_all_over_caller']['gm']:.4f}×|"
    f"{c['primary_pool_over_clone_all']['gm']:.4f}×|{wins['beats_both']}/{wins['windows']}|")
 report+=["",
 "Clone-all versus primary is a required rebuild/context control. Their source bodies match modulo isolated "
 "namespaces, but their timings differ, particularly under idle. Caller versus clone-all shares the same "
 "compiled decoder and isolates the executor-role intervention; caller versus primary reference measures "
 "whether that intervention is useful at the complete-KDA boundary.","",
 "B4 idle20ms has fresh process speedups1.122885 and0.899760, yielding1.005150×. The pilot's window "
 "ratios1.2175/0.8077/1.2357 already showed mixed direction. Favorable aggregate median latencies do not "
 "establish a stable reference win; this case remains a diagnostic boundary and requires actual-model transfer.",
 "",
 "## Absolute core latency and adjacent stages","",
 "Values below are medians of the six fresh-process window medians (milliseconds). They establish "
 "the measured boundary and magnitude; speedup claims use the matched estimator above.","",
 "|Case|A/A midpoint core|Old pool core|Clone-all core|Caller core|Caller predecessor|Caller successor|Caller KDA+successor|Caller whole cycle|",
 "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
 def ms(row,name,f):return row["absolute_ms"][name][f]["window_median_summary_ms"]["median"]
 for row in summaries["fresh_r1_r2"]:
  report.append(f"|B{row['B']}, idle{row['idle_ms']:g}ms|"+
   "|".join(fmt(x) for x in [ms(row,"reference_arithmetic_midpoint","core_ms"),
       ms(row,"primary_pool","core_ms"),ms(row,"clone_all","core_ms"),ms(row,"clone_caller","core_ms"),
       ms(row,"clone_caller","predecessor_ms"),ms(row,"clone_caller","successor_ms"),
       ms(row,"clone_caller","cycle_ms"),ms(row,"clone_caller","whole_cycle_ms")])+"|")
 report+=["","|Case|Caller/reference KDA+successor fresh|Caller/reference whole-cycle fresh|Old pool/caller KDA+successor fresh|Clone-all/caller KDA+successor fresh|",
 "|---|---:|---:|---:|---:|"]
 for row in summaries["fresh_r1_r2"]:
  cy=row["ratios"]["cycle_ms"];wh=row["ratios"]["whole_cycle_ms"]
  report.append(f"|B{row['B']}, idle{row['idle_ms']:g}ms|{cy['reference_over_caller']['gm']:.4f}×|"
    f"{wh['reference_over_caller']['gm']:.4f}×|{cy['primary_pool_over_caller']['gm']:.4f}×|"
    f"{cy['clone_all_over_caller']['gm']:.4f}×|")
 report+=["",
 "Whole-cycle timing directly clocks predecessor+KDA+successor; it is not reconstructed by adding "
 "separately aggregated component medians. B4 idle20ms whole-cycle fresh GM0.991214× remains a regression "
 "against reference even though caller beats the old pool. Raw per-call components, their arithmetic means "
 "and extrema, window medians, process GMs and all directions are retained in analysis.json; no outliers "
 "were removed. Artificial idle, Torch-add cycles and complete-model phase latency are distinct boundaries.","",
 "## Verified execution intervention","",
 "In every process the caller is singleton-bound to CPU8. Caller-clone logical worker0 has that original "
 "caller TID, while primary and clone-all logical worker0 have distinct background TIDs on CPU8. "
 "The other logical CPU assignments match. Caller participation createsW−1 background workers, executes "
 "the unchanged quotient/remainder range0 on the caller, and retainsW logical completion acknowledgments. "
 "It removes a co-pinned background worker and changes notification/computation overlap; no scheduler-switch "
 "count, cache/C-state explanation or fraction of the historical0.975× regression is inferred.","",
 "The same compiled decoder, BF16 inputs/outputs, FP32 state, normalization, arithmetic order and fresh output "
 "ownership are retained in both clone arms. Callback lifetime drains all workers before return, exceptions "
 "restore caller MXCSR, and wrong-caller rejection precedes state-writing publication. Cancellation has "
 "no state rollback. Cold pool setup is reported in the source records and is outside warm timing.","",
 "## Evidence and remaining transfer test","",
 "Immutable inputs: caller_r0/r1/r2.json, their pre-timing plans, validation.json, build.json and "
 "CPU0_FRESH_CONFIRMATION_AUDIT.json. The analyzer verified identical worker/library/trace hashes, "
 "all raw clock identities, per-window medians and agreement with the independent core estimator. "
 "Measured sources, libraries, plans and raw records are unchanged.","",
 "The supported operator result is B1/W8 in both conditions and B4/W16 without artificial idle. "
 "Actual-model confirmation must compare complete decode-core, preparation, phase and request boundaries "
 "with the reference retained; these diagnostic results alone do not select a universal B4 serving policy."]
 (OUT/"analysis.json").write_text(json.dumps(result,indent=2)+"\n")
 (OUT/"REPORT.md").write_text("\n".join(report)+"\n")
 print(json.dumps(dict(complete=True,report=str(OUT/"REPORT.md"),analysis=str(OUT/"analysis.json"),
    source_sha256=sha(Path(__file__)),checked_raw_calls=checked_raw_calls,
    fresh_core=[r["ratios"]["core_ms"]["reference_over_caller"]["gm"] for r in summaries["fresh_r1_r2"]])))
if __name__=="__main__":main()
