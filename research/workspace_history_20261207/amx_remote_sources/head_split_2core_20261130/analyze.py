"""Summarize exploratory same-input A/B/A core windows without mixing cohorts."""
from pathlib import Path
import hashlib
import json
import math
import statistics

assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
DATA=ROOT/"reports/kda_system/head_split_2core_20261130"
COHORTS={
    "window_c64_b1":[f"window_split_rep{i}.json" for i in range(3)],
    "direct_c64_b1":[f"direct_split_rep{i}.json" for i in range(3)],
    "tuned_c64_b1":[f"tuned_split_rep{i}.json" for i in range(3)],
    "geometry_c32_b1":[f"geometry_c32_b1_rep{i}.json" for i in range(3)],
    "geometry_c64_b2":[f"geometry_c64_b2_rep{i}.json" for i in range(3)],
}
result={"complete":True,"analysis_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"cohorts":{}}
for cohort,files in COHORTS.items():
    reps=[json.loads((DATA/f).read_text()) for f in files]
    assert all(r["complete"] for r in reps)
    arms=list(reps[0]["measurements"])
    assert all(list(r["measurements"])==arms for r in reps)
    per_rep=[]
    for r in reps:
        data=r["measurements"]
        count=len(data["baseline_A"])
        assert all(len(rows)==count for rows in data.values())
        base_wall=[(data["baseline_A"][i]["wall_ms"]+data["baseline_B"][i]["wall_ms"])/2 for i in range(count)]
        base_cpu=[(data["baseline_A"][i]["cpu_ms"]+data["baseline_B"][i]["cpu_ms"])/2 for i in range(count)]
        aa=[abs(data["baseline_A"][i]["wall_ms"]-data["baseline_B"][i]["wall_ms"])/base_wall[i] for i in range(count)]
        row=dict(baseline_wall_ms=statistics.median(base_wall),
                 baseline_cpu_ms=statistics.median(base_cpu),
                 baseline_busy_cores=statistics.median(base_cpu[i]/base_wall[i] for i in range(count)),
                 aa_max_pct=max(aa)*100,
                 aa_median_pct=statistics.median(aa)*100,
                 arms={},
                 validation_max_nrms=max(x["nrms"] for v in r["validation"].values() for x in v.values()))
        for arm in arms:
            if arm.startswith("baseline_"): continue
            vals=data[arm]
            row["arms"][arm]=dict(wall_ms=statistics.median(x["wall_ms"] for x in vals),
                cpu_ms=statistics.median(x["cpu_ms"] for x in vals),
                busy_cores=statistics.median(x["cpu_ms"]/x["wall_ms"] for x in vals),
                speedup=statistics.median(base_wall[i]/vals[i]["wall_ms"] for i in range(count)),
                cpu_cost_ratio=statistics.median(vals[i]["cpu_ms"]/base_cpu[i] for i in range(count)),
                max_minor_faults=max(x["minor_faults"] for x in vals))
        per_rep.append(row)
    summary={}
    for arm in per_rep[0]["arms"]:
        rows=[r["arms"][arm] for r in per_rep]
        summary[arm]=dict(speedup_geomean=math.exp(statistics.mean(math.log(x["speedup"]) for x in rows)),
                          speedup_range=[min(x["speedup"] for x in rows),max(x["speedup"] for x in rows)],
                          wall_ms_range=[min(x["wall_ms"] for x in rows),max(x["wall_ms"] for x in rows)],
                          cpu_cost_ratio_range=[min(x["cpu_cost_ratio"] for x in rows),max(x["cpu_cost_ratio"] for x in rows)],
                          busy_cores_range=[min(x["busy_cores"] for x in rows),max(x["busy_cores"] for x in rows)],
                          max_minor_faults=max(x["max_minor_faults"] for x in rows))
    result["cohorts"][cohort]=dict(files=files,per_rep=per_rep,
        baseline_wall_ms_range=[min(r["baseline_wall_ms"] for r in per_rep),max(r["baseline_wall_ms"] for r in per_rep)],
        baseline_busy_cores_range=[min(r["baseline_busy_cores"] for r in per_rep),max(r["baseline_busy_cores"] for r in per_rep)],
        aa_max_pct=max(r["aa_max_pct"] for r in per_rep),
        validation_max_nrms=max(r["validation_max_nrms"] for r in per_rep),
        arms=summary)
(DATA/"analysis.json").write_text(json.dumps(result,indent=2)+"\n")
for name,c in result["cohorts"].items():
    print(name,"baseline",c["baseline_wall_ms_range"],"AAmax",round(c["aa_max_pct"],3),"NRMS",round(c["validation_max_nrms"],6))
    for arm,a in c["arms"].items():
        print(" ",arm,"speedup",round(a["speedup_geomean"],4),"range",[round(z,4) for z in a["speedup_range"]],
              "wall",[round(z,4) for z in a["wall_ms_range"]],
              "CPU_cost",[round(z,3) for z in a["cpu_cost_ratio_range"]],
              "busy",[round(z,1) for z in a["busy_cores_range"]],
              "max_faults",a["max_minor_faults"])
