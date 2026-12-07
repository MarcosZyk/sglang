"""Aggregate same-domain versus adjacent-thread team negative control."""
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
runs=[read_json(f"partner_rep{i}.json") for i in range(3)]
assert all(r["complete"] and len(r["windows"])==12 for r in runs)
reps=[]
for run in runs:
    assert all(all(v.values()) for v in run["validation"].values())
    rows=[]
    for w in run["windows"]:
        by={}
        for c in w["calls"]:by.setdefault(c["arm"],[]).append(c)
        same=st.mean(c["wall_ms"] for c in by["same"])
        partner=st.mean(c["wall_ms"] for c in by["partner"])
        rows.append(dict(same_ms=same,partner_ms=partner,
                         partner_over_same=partner/same,
                         same_AA=100*abs(by["same"][0]["wall_ms"]-by["same"][1]["wall_ms"])/same,
                         partner_AA=100*abs(by["partner"][0]["wall_ms"]-by["partner"][1]["wall_ms"])/partner))
    reps.append(dict(rep=run["rep"],same_domain_teams=run["mapping"]["same"]["same_domain"],
                     partner_domain_teams=32-run["mapping"]["partner"]["same_domain"],
                     same_ms=st.median(x["same_ms"] for x in rows),
                     partner_ms=st.median(x["partner_ms"] for x in rows),
                     partner_over_same=st.median(x["partner_over_same"] for x in rows),
                     same_AA_max=max(x["same_AA"] for x in rows),
                     partner_AA_max=max(x["partner_AA"] for x in rows)))
summary=dict(complete=True,reps=reps,
             partner_over_same_geomean=math.exp(st.mean(math.log(r["partner_over_same"]) for r in reps)),
             partner_over_same_range=[min(r["partner_over_same"] for r in reps),
                                    max(r["partner_over_same"] for r in reps)])
(OUT/"partner_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
