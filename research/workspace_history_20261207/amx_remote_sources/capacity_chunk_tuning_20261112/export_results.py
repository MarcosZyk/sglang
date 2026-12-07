"""Compact complete-operator latency and direct-ratio exports."""
from capacity_common import *
import csv
a=json.loads((O/"AGGREGATE_round03.json").read_text());assert a["complete"] and a["accepted_observations"]==51
model=json.loads((O/"CAPACITY_MODEL_AUDIT.json").read_text());lookup={(r["case"],r["variant"]):r for r in model["results"]}
fields=["case","lengths","B","H","P","C","state_tile","prep_jobs","prep_executing_workers","state_jobs","state_executing_workers","anchor_ms","capacity_ms","amx_ms","anchor_to_capacity","capacity_to_amx","anchor_to_amx","AA_max_deviation"]
csvpath=O/"CONFIRMED_LATENCIES.csv";assert not csvpath.exists()
with csvpath.open("w") as f:
    writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
    for r in a["results"]:
        c=r["case"];v=r["candidate"];p=v["parameters"];m=lookup[(c["name"],v["id"])]
        writer.writerow({"case":c["name"],"lengths":"+".join(map(str,c["lengths"])),"B":len(c["lengths"]),"H":c["heads"],"P":c["cores"],"C":p["chunk"],"state_tile":p["state_tile"],
            "prep_jobs":v["counts"]["jobs"]["inter-coefficients + inverse"],"prep_executing_workers":m["partitions"]["inter-coefficients + inverse"]["executing_workers"],
            "state_jobs":v["counts"]["jobs"]["state + snapshots"],"state_executing_workers":m["partitions"]["state + snapshots"]["executing_workers"],
            **{arm+"_ms":r["latency_ms"][arm]["median"] for arm in ["anchor","capacity","amx"]},
            **{name:r["ratios"][name]["median"] for name in ["anchor_to_capacity","capacity_to_amx","anchor_to_amx"]},"AA_max_deviation":r["maximum_AA_deviation"]})
# A literal best confirmed parameter per geometry, preserving every direct ratio.
best=[]
for c in json.loads((O/"CONFIRM_SELECTION.json").read_text())["cases"]:
    rows=[r for r in a["results"] if r["case"]["name"]==c["name"]]
    winner=max(rows,key=lambda r:r["ratios"]["anchor_to_capacity"]["geomean"])
    gain=winner["ratios"]["anchor_to_capacity"]["geomean"]
    best.append({"case":c["name"],"cores":c["cores"],"heads":c["heads"],"best_confirmed":winner["candidate"]["parameters"] if gain>1 else ANCHOR,
                 "best_capacity_ratio_geomean":max(1,gain),"source":winner["raw_sources"],
                 "fixed_policy_retained_by_predeclared5percent_rule":gain<=1.05,
                 "scope":"Best of the declared confirmed set plus the C64 anchor, not a global optimum. Near-P tuning can lose."})
write(O/"CONFIRMED_REFERENCE_CHOICES.json",{"complete":True,"utc":utc(),"cases":best,"aggregation_sha256":sha(O/"AGGREGATE_round03.json"),
      "H32_primary_policy":"The M/L training geometries still retain C64. Short-C48 has a measured ~3.6% gain. State matching improves the separate H8 case."})
print("EXPORTED",len(a["results"]),"matched contrasts",flush=True)
