"""Analyze output allocation policy control at 4K."""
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
runs=[read_json(f"bench_L4096_out1_rep{i}.json") for i in range(3)]
assert all(r["complete"] and len(r["windows"])==10 and r["output_mode"]==1 for r in runs)
reps=[]
for run in runs:
    rows=[]
    for w in run["windows"]:
        by={}
        for c in w["calls"]:by.setdefault(c["arm"],[]).append(c)
        base=st.mean(x["wall_ms"] for x in by["base"])
        row=dict(base=base,base_aa=100*abs(by["base"][0]["wall_ms"]-by["base"][1]["wall_ms"])/base)
        for arm in ("solo","rep2","team2w2","team2w4","team2w8","global2w8"):
            row[arm]=st.mean(x["wall_ms"] for x in by[arm])
        rows.append(row)
    reps.append(dict(rep=run["rep"],base_ms=st.median(x["base"] for x in rows),
        base_aa_max=max(x["base_aa"] for x in rows),
        arms={arm:dict(wall_ms=st.median(x[arm] for x in rows),
                       speedup=st.median(x["base"]/x[arm] for x in rows))
              for arm in ("solo","rep2","team2w2","team2w4","team2w8","global2w8")}))
summary=dict(complete=True,reps=reps,
    base_ms_median=st.median(r["base_ms"] for r in reps),
    base_aa_max=max(r["base_aa_max"] for r in reps),
    arms={arm:dict(wall_ms_median=st.median(r["arms"][arm]["wall_ms"] for r in reps),
                   speedup_geomean=math.exp(st.mean(math.log(r["arms"][arm]["speedup"]) for r in reps)))
          for arm in reps[0]["arms"]})
(OUT/"output1_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
