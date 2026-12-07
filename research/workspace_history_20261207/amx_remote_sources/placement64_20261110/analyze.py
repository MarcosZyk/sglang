"""Read-only derivation of completed placement probes; never Torch/benchmark.
Run CPU30 only after root confirms timing is complete.
"""
from pathlib import Path
import argparse,datetime,hashlib,json,math,os,statistics
ROOT=Path("/workspace")
OUT=ROOT/"reports/kda_system/placement64_20261110"
SRC=ROOT/"research/kda_system/placement64_20261110"
ARMS=["baseline_A","baseline_B","identity64","roundrobin64"]
FIELDS=["predecessor_ms","core_ms","successor_ms","cycle_ms","whole_cycle_ms"]
COMPARISONS=["reference_over_identity","reference_over_placement","identity_over_placement","baseline_A_over_baseline_B"]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def gm(xs):return math.exp(statistics.mean(map(math.log,xs)))
def close(x,y):assert math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-9),(x,y)
def stats(xs):return dict(n=len(xs),median=statistics.median(xs),arithmetic_mean=statistics.mean(xs),minimum=min(xs),maximum=max(xs))

def main():
 p=argparse.ArgumentParser();p.add_argument("--reps",type=int,nargs="+",required=True);a=p.parse_args()
 assert Path("/.dockerenv").exists() and os.sched_getaffinity(0)=={30}
 reps=sorted(set(a.reps));assert all(r>=0 for r in reps)
 build=read(OUT/"build.json");validation=read(OUT/"validation.json")
 assert build["complete"] and validation["complete"] and len(validation["checks"])==14
 paths=[OUT/"build.json",OUT/"validation.json",OUT/"source_audit.json"]
 source_files={"worker_source_sha256":SRC/"worker.py","builder_source_sha256":SRC/"build.py",
               "planner_source_sha256":ROOT/"research/kda_system/placement64_plan.py",
               "wrapper_source_sha256":SRC/"run.sh","lock_guard_source_sha256":SRC/"lock_guard.py",
               "preselected_plan_doc_sha256":SRC/"PLAN.md",
               "primary_sha256":ROOT/".cache/torch_extensions/kda_flow/kda_flow.so",
               "trace_sha256":ROOT/"reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt",
               "library_sha256":ROOT/".cache/torch_extensions/kda_placement_probe_20261110/kda_placement_probe_20261110.so"}
 frozen={str(path.relative_to(ROOT)):sha(path) for path in paths+list(source_files.values())}
 for rel,h in {**build["hashes"],**build["frozen_primary_unchanged"]}.items():
  assert sha(ROOT/rel)==h,rel;frozen[rel]=h
 records=[];identities=[];raw_calls=0
 for rep in reps:
  rawpath=OUT/f"placement_r{rep}.json";planpath=OUT/f"placement_r{rep}_plan.json"
  d=read(rawpath);plan=read(planpath)
  frozen[str(rawpath.relative_to(ROOT))]=sha(rawpath);frozen[str(planpath.relative_to(ROOT))]=sha(planpath)
  assert d["complete"] and d["rep"]==rep and len(d["rows"])==3
  assert plan["frozen_before_new_timing"] and plan["expected_timed_calls"]==720
  assert plan["windows"]==3 and plan["calls_per_window"]==plan["layers"]==20
  assert plan["idle_ms"]==0 and set(plan["arms"])==set(ARMS)
  assert d["plan_sha256"]==sha(planpath) and plan["validation_sha256"]==sha(OUT/"validation.json")
  assert d["build_receipt_sha256"]==sha(OUT/"build.json")
  for field,path in source_files.items():
   assert d[field]==plan[field]==validation[field]==sha(path),field
  assert d["build_source_audit"]==build["source_audit"]
  team=d["original_omp_team"];after=d["original_omp_team_after"]
  assert len(team)==len(after)==64 and [x[2] for x in team]==sorted(x[2] for x in team)
  assert all(z["valid"] and z["tid"]==x[1] and z["cpu"]==x[2] and z["mask"]==str(x[2]) for x,z in zip(team,after))
  ids=dict(rep=rep,caller_tid=team[0][1],caller_cpu=team[0][2],original_team_preserved=True,
           job32_domains=[d["cold_mapping_plans"]["32"]["identity_active_domains"],
                          d["cold_mapping_plans"]["32"]["permuted_active_domains"]],
           job128_domains=[d["cold_mapping_plans"]["128"]["identity_active_domains"],
                           d["cold_mapping_plans"]["128"]["permuted_active_domains"]])
  assert ids["job32_domains"]==[[22,10,0],[11,11,10]]
  assert ids["job128_domains"]==[[22,21,21],[22,21,21]]
  identities.append(ids);seen=[]
  for row in d["rows"]:
   name=row["case"]["name"];seen.append(name)
   assert row["case"] in plan["cases"] and row["jobs"]==row["B"]*32
   assert set(row["variants"])==set(ARMS)
   for w in range(3):
    med={};raw={}
    for arm in ARMS:
     z=row["variants"][arm]["windows"][w]
     assert z["window"]==w and z["outputs_bitwise"] and z["final_state_bitwise"] and z["returned_state_owned"]
     assert z["verified_outputs"]==20
     raw[arm]={f:z["raw_"+f] for f in FIELDS}
     assert all(len(v)==20 and all(math.isfinite(x) and x>=0 for x in v) for v in raw[arm].values())
     med[arm]={f:statistics.median(v) for f,v in raw[arm].items()}
     for f in FIELDS:close(med[arm][f],z[f])
     for j in range(20):
      close(raw[arm]["core_ms"][j]+raw[arm]["successor_ms"][j],raw[arm]["cycle_ms"][j])
      close(raw[arm]["predecessor_ms"][j]+raw[arm]["cycle_ms"][j],raw[arm]["whole_cycle_ms"][j])
     raw_calls+=20
    aa={f:(med["baseline_A"][f]+med["baseline_B"][f])/2 for f in FIELDS}
    ratios={};directions={}
    for f in FIELDS:
     identity=med["identity64"][f];placed=med["roundrobin64"][f]
     ratios[f]=dict(reference_over_identity=aa[f]/identity,reference_over_placement=aa[f]/placed,
                    identity_over_placement=identity/placed,
                    baseline_A_over_baseline_B=med["baseline_A"][f]/med["baseline_B"][f])
     directions[f]=dict(placement_beats_identity=placed<identity,
       placement_beats_both_references=placed<min(med["baseline_A"][f],med["baseline_B"][f]),
       placement_slower_than_both_references=placed>max(med["baseline_A"][f],med["baseline_B"][f]),
       identity_beats_both_references=identity<min(med["baseline_A"][f],med["baseline_B"][f]))
    records.append(dict(rep=rep,case=name,B=row["B"],T=row["T"],jobs=row["jobs"],window=w,
         window_median_ms=med,reference_arithmetic_midpoint_ms=aa,ratios=ratios,directions=directions,raw_ms=raw))
  assert set(seen)=={"B1_decode","B1_append1048","B4_decode"}
 assert raw_calls==720*len(reps) and len(records)==9*len(reps)
 groups=[("all_completed",reps)]
 if 0 in reps:groups.append(("pilot_r0",[0]))
 fresh=[r for r in reps if r!=0]
 if fresh:groups.append(("fresh_confirmations",fresh))
 summaries={}
 for label,selected in groups:
  results=[]
  for case in ["B1_decode","B1_append1048","B4_decode"]:
   rs=[r for r in records if r["rep"] in selected and r["case"]==case]
   ratios={f:{cmp:dict(gm=gm([r["ratios"][f][cmp] for r in rs]),
                       **stats([r["ratios"][f][cmp] for r in rs])) for cmp in COMPARISONS} for f in FIELDS}
   counts={f:{flag:sum(r["directions"][f][flag] for r in rs) for flag in rs[0]["directions"][f]}
           for f in FIELDS}
   absolute={arm:{f:dict(window_median_ms=stats([r["window_median_ms"][arm][f] for r in rs]),
                    raw_call_ms=stats([x for r in rs for x in r["raw_ms"][arm][f]]))
                    for f in FIELDS} for arm in ARMS}
   absolute["reference_arithmetic_midpoint"]={f:dict(window_median_ms=stats([r["reference_arithmetic_midpoint_ms"][f] for r in rs])) for f in FIELDS}
   processes=[]
   for rep in selected:
    prs=[r for r in rs if r["rep"]==rep]
    processes.append(dict(rep=rep,ratio_gm={f:{cmp:gm([r["ratios"][f][cmp] for r in prs])
                    for cmp in COMPARISONS} for f in FIELDS}))
   results.append(dict(case=case,reps=selected,n_windows=len(rs),ratios=ratios,directions=counts,
                       absolute_ms=absolute,processes=processes))
  summaries[label]=results
 for rel,h in frozen.items():assert sha(ROOT/rel)==h,rel
 result=dict(complete=True,analyzer_sha256=sha(Path(__file__)),utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    scope="Derived placement analysis only; no Torch/benchmark; source/plan/raw dependencies unchanged",
    statistic="Per-window20-call medians; arithmetic(reference_A,reference_B) midpoint. "
              "GM paired ratios over3 windows/process and equally weighted processes. Aggregate median quotients are not substituted.",
    ratio_direction="baseline latency/candidate latency; above1 denominator faster",
    verification=dict(raw_calls=raw_calls,paired_windows=len(records),all_clocks_additive=True,
            window_medians_recomputed=True,all_outputs_states_owned_bitwise=True,
            actual64_team_preserved=True,source_plan_library_hashes=True),
    frozen_hashes=frozen,identities=identities,summaries=summaries,window_records=records)
 report=["# Placement-only KDA probe","",
 "This experiment remaps existing64 whole-head bins onto actual OpenMP workers. "
 "Reference A/A controls the original path; identity64 controls clone/64-callback/entry overhead; "
 "identity64 versus roundrobin64 shares one compiled body and isolates fixed-bin ownership. "
 "No numerical, head-splitting, thread-count or affinity change belongs to this experiment.","",
 "## Scope and estimator","",
 f"Analyzed completed processes{reps}: {raw_calls} measured KDA calls and{len(records)} paired windows. "
 "Each process uses three cases, four arms and three20-call windows. Operands are trained-prefill "
 "activation length proxies with prepared FP32 states, not captured native decode/continuation trajectories. "
 "Raw clock identities, bitwise output/state/ownership, fixed hashes and original64 team lifetimes pass.","",
 "Within each window the reference is arithmetic(A median,B median). Ratios use baseline/candidate "
 "latency and are geometrically averaged over windows and equally weighted processes. Displayed "
 "absolute median quotients are not the estimator. Whole cycle directly clocks predecessor+KDA+successor; "
 "KDA+successor is a separate boundary. No artificial idle is included.",""]
 for label,rows in summaries.items():
  report += [f"## {label}","",
    "|Case|Ref / identity core|Ref / placement core|Identity / placement core|Identity / placement KDA+successor|Ref / placement whole-cycle|Placement core wins identity|Placement core wins both refs|",
    "|---|---:|---:|---:|---:|---:|---:|---:|"]
  for row in rows:
   c=row["ratios"]["core_ms"];cy=row["ratios"]["cycle_ms"];wh=row["ratios"]["whole_cycle_ms"]
   report.append(f"|{row['case']}|{c['reference_over_identity']['gm']:.4f}×|{c['reference_over_placement']['gm']:.4f}×|"
     f"{c['identity_over_placement']['gm']:.4f}×|{cy['identity_over_placement']['gm']:.4f}×|"
     f"{wh['reference_over_placement']['gm']:.4f}×|{row['directions']['core_ms']['placement_beats_identity']}/{row['n_windows']}|"
     f"{row['directions']['core_ms']['placement_beats_both_references']}/{row['n_windows']}|")
 report += ["","## Absolute timings and negative directions","",
    "Values are medians of completed-process window medians in milliseconds; all raw calls and extrema "
    "remain in analysis.json without filtering.","",
    "|Case|A/A core|Identity core|Placement core|Placement successor|Placement KDA+successor|Placement whole-cycle|",
    "|---|---:|---:|---:|---:|---:|---:|"]
 for row in summaries["all_completed"]:
  def ms(arm,f):return row["absolute_ms"][arm][f]["window_median_ms"]["median"]
  report.append("|"+row["case"]+"|"+"|".join(f"{x:.6f}" for x in [
       ms("reference_arithmetic_midpoint","core_ms"),ms("identity64","core_ms"),
       ms("roundrobin64","core_ms"),ms("roundrobin64","successor_ms"),
       ms("roundrobin64","cycle_ms"),ms("roundrobin64","whole_cycle_ms")])+"|")
 report+=["","|Rep|Case|Window|Identity / placement core|Ref / placement core|Identity / placement KDA+successor|Ref / placement whole-cycle|",
          "|---:|---|---:|---:|---:|---:|---:|"]
 for r in records:
  report.append(f"|{r['rep']}|{r['case']}|{r['window']}|{r['ratios']['core_ms']['identity_over_placement']:.6f}|"
       f"{r['ratios']['core_ms']['reference_over_placement']:.6f}|"
       f"{r['ratios']['cycle_ms']['identity_over_placement']:.6f}|"
       f"{r['ratios']['whole_cycle_ms']['reference_over_placement']:.6f}|")
 report+=["","A placement gain over identity64 that fails to beat reference retains clone/new-entry overhead "
          "as a practical limitation. A gain over reference without a consistent same-library "
          "identity/placement gain does not establish this placement mechanism. Every mixed/negative "
          "window is preserved; an inconsistent control is omitted from the final policy. This probe "
          "does not explain other executor gains or assert a memory-bandwidth/cache cause.","",
          "Source, build, separate14-cohort validation, immutable pre-timing plans and raw results are "
          "verified. B1 remaps active domains22/10/0→11/11/10; B4 remains22/21/21 in both arms. "
          "This changes actual job ownership, not the number of original jobs or fixed bins."]
 (OUT/"analysis.json").write_text(json.dumps(result,indent=2)+"\n")
 (OUT/"REPORT.md").write_text("\n".join(report)+"\n")
 print(json.dumps(dict(complete=True,reps=reps,raw_calls=raw_calls,report=str(OUT/"REPORT.md"),
      core=[dict(case=r["case"],identity_over_placement=r["ratios"]["core_ms"]["identity_over_placement"]["gm"],
      reference_over_placement=r["ratios"]["core_ms"]["reference_over_placement"]["gm"]) for r in summaries["all_completed"]])))
if __name__=="__main__":main()
