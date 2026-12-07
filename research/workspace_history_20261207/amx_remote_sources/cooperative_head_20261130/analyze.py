"""Aggregate three-process A/A/B windows and observer-only worker breakdowns."""
from pathlib import Path
import gzip
import json
import math
import statistics as st

assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent
OUT=HERE/"evidence" if (HERE/"evidence").exists() else Path("/workspace/reports/kda_system/cooperative_head_20261130")
def read_json(name):
    path=OUT/name
    compressed=Path(str(path)+".gz")
    if compressed.exists():
        with gzip.open(compressed,"rt") as stream:
            return json.load(stream)
    return json.loads(path.read_text())
validation=read_json("validation.json")
assert validation["complete"] and len(validation["records"])==270
assert all(r["output_bitwise"] and r["state_bitwise"] for r in validation["records"])
result=dict(complete=True,validation=dict(count=len(validation["records"]),
    bitwise_count=sum(r["output_bitwise"] and r["state_bitwise"] for r in validation["records"]),
    same_domain_teams=validation["same_domain_teams"],
    total_teams=validation["total_teams"]),lengths={})
for length in (4096,6843,8192):
    runs=[read_json(f"bench_L{length}_out0_rep{i}.json")
          for i in range(3)]
    assert all(r["complete"] and len(r["windows"])==10 for r in runs)
    assert len({r["binary_sha256"] for r in runs})==1
    reps=[]
    for run in runs:
        window_rows=[]
        for win in run["windows"]:
            calls=win["calls"]
            arms={}
            for c in calls:arms.setdefault(c["arm"],[]).append(c)
            base=st.mean(c["wall_ms"] for c in arms["base"])
            aa=abs(arms["base"][0]["wall_ms"]-arms["base"][1]["wall_ms"])/base
            row=dict(base_wall_ms=base,base_cpu_ms=st.mean(c["process_cpu_ms"] for c in arms["base"]),
                     aa_pct=aa*100,arms={})
            for arm,vals in arms.items():
                if arm=="base":continue
                wall=st.mean(c["wall_ms"] for c in vals)
                cpu=st.mean(c["process_cpu_ms"] for c in vals)
                arm_aa=(100*abs(vals[0]["wall_ms"]-vals[1]["wall_ms"])/wall
                        if len(vals)==2 else None)
                row["arms"][arm]=dict(wall_ms=wall,cpu_ms=cpu,
                    speedup=base/wall,cpu_ratio=cpu/row["base_cpu_ms"],
                    aa_pct=arm_aa,max_minor_faults=max(c["minor_faults"] for c in vals))
            window_rows.append(row)
        arms={}
        for arm in window_rows[0]["arms"]:
            vals=[w["arms"][arm] for w in window_rows]
            arms[arm]=dict(wall_ms=st.median(v["wall_ms"] for v in vals),
                speedup=st.median(v["speedup"] for v in vals),
                cpu_ratio=st.median(v["cpu_ratio"] for v in vals),
                aa_max_pct=max((v["aa_pct"] or 0) for v in vals),
                max_minor_faults=max(v["max_minor_faults"] for v in vals))
        profiles={}
        for arm,rows in run["profile"].items():
            active=[r for r in rows if r[7]>0]
            profiles[arm]=dict(owner_loop_max_ms=max(r[7] for r in active),
               prep_sum_ms=sum(r[4] for r in active),
               consume_sum_ms=sum(r[5] for r in active),
               wait_sum_ms=sum(r[6] for r in active),
               wait_fraction=sum(r[6] for r in active)/sum(r[7] for r in active),
               active_workers=len(active),
               same_domain_teams=validation["same_domain_teams"] if arm.startswith("team") else None)
        reps.append(dict(rep=run["rep"],base_wall_ms=st.median(w["base_wall_ms"] for w in window_rows),
            base_cpu_ms=st.median(w["base_cpu_ms"] for w in window_rows),
            base_aa_max_pct=max(w["aa_pct"] for w in window_rows),
            base_aa_median_pct=st.median(w["aa_pct"] for w in window_rows),
            arms=arms,profile=profiles))
    summary={}
    for arm in reps[0]["arms"]:
        a=[r["arms"][arm] for r in reps]
        summary[arm]=dict(wall_ms_median=st.median(x["wall_ms"] for x in a),
            wall_ms_range=[min(x["wall_ms"] for x in a),max(x["wall_ms"] for x in a)],
            speedup_geomean=math.exp(st.mean(math.log(x["speedup"]) for x in a)),
            speedup_range=[min(x["speedup"] for x in a),max(x["speedup"] for x in a)],
            cpu_ratio_median=st.median(x["cpu_ratio"] for x in a),
            aa_max_pct=max(x["aa_max_pct"] for x in a),
            max_minor_faults=max(x["max_minor_faults"] for x in a))
    result["lengths"][str(length)]=dict(reps=reps,
        base_wall_ms_median=st.median(r["base_wall_ms"] for r in reps),
        base_wall_ms_range=[min(r["base_wall_ms"] for r in reps),
                            max(r["base_wall_ms"] for r in reps)],
        base_aa_max_pct=max(r["base_aa_max_pct"] for r in reps),
        arms=summary)
(OUT/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
for length,x in result["lengths"].items():
    print("L",length,"base",round(x["base_wall_ms_median"],3),
          "base_AA_max",round(x["base_aa_max_pct"],2))
    for arm,a in x["arms"].items():
        print(" ",arm,"wall",round(a["wall_ms_median"],3),
              "speedup",round(a["speedup_geomean"],3),
              "range",[round(v,3) for v in a["speedup_range"]],
              "cpu_ratio",round(a["cpu_ratio_median"],3),
              "AAmax",round(a["aa_max_pct"],2),
              "faults",a["max_minor_faults"])
    for arm in ("rep2","team2w2","team2w4","global2w4"):
        p=[r["profile"][arm] for r in x["reps"]]
        print("  PROFILE",arm,"owner",round(st.median(y["owner_loop_max_ms"] for y in p),3),
              "wait_frac",round(st.median(y["wait_fraction"] for y in p),3),
              "prep_sum",round(st.median(y["prep_sum_ms"] for y in p),1),
              "consume_sum",round(st.median(y["consume_sum_ms"] for y in p),1))
print("SUMMARY_COMPLETE",OUT/"summary.json")
