"""Aggregate per-process paired ratios; retain A/A and raw evidence."""
from pathlib import Path
import json,math,statistics,csv,collections
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
DEST=ROOT/"reports/kda_system/decode_custom_20261202"
gm=lambda a:math.exp(statistics.mean(math.log(x) for x in a))
cold=collections.defaultdict(list)
for path in sorted(DEST.glob("cold_*.json")):
 d=json.loads(path.read_text())
 if not d["complete"]:continue
 groups=collections.defaultdict(list)
 for r in d["rows"]:groups[(r["B"],r["baseline"],r["candidate"],d.get("wait_policy","PASSIVE"))].append(r)
 for key,rs in groups.items():
  cold[key].append({"seed":d["seed"],"speedup":statistics.median(r["speedup"] for r in rs),
   "baseline_ms":statistics.median((r["base0_ms"]+r["base1_ms"])/2 for r in rs),
   "candidate_ms":statistics.median(r["candidate_ms"] for r in rs),
   "aa_max":max(r["aa"] for r in rs),"n":len(rs)})
rows=[]
for (B,base,cand,policy),rs in sorted(cold.items()):
 rows.append({"B":B,"wait_policy":policy,"baseline":base,"candidate":cand,"baseline_ms":statistics.median(r["baseline_ms"] for r in rs),
 "candidate_ms":statistics.median(r["candidate_ms"] for r in rs),"speedup":gm([r["speedup"] for r in rs]),
 "process_min":min(r["speedup"] for r in rs),"process_max":max(r["speedup"] for r in rs),
 "aa_max":max(r["aa_max"] for r in rs),"aa_pass":max(r["aa_max"] for r in rs)<=.05,
 "processes":len(rs),"triplets":sum(r["n"] for r in rs),"state_effective_GBs":2*B*32*128*128*4/(statistics.median(r["candidate_ms"] for r in rs)*1e6),
 "per_process":rs})
serving=collections.defaultdict(list)
for path in sorted((DEST/"serving").glob("main_*/status.json")):
 d=json.loads(path.read_text())
 if not d["complete"]:continue
 raw={x["arm"]:x for x in d["rows"]};groups=collections.defaultdict(list)
 for pair in d["pairs"]:
  a,c,b=[raw[k] for k in pair["arms"]]
  values={**c["metrics"],"decode_operator_ms":c["decode_operator_ms"]}
  for metric in values:
   if values[metric] is None:continue
   av=a.get(metric,a["metrics"].get(metric));bv=b.get(metric,b["metrics"].get(metric));cv=values[metric]
   groups[(c["B"],c["variant"],metric)].append({"baseline_ms":(av+bv)/2,"candidate_ms":cv,
     "speedup":((av+bv)/2)/cv,"aa":abs(av-bv)/((av+bv)/2)})
 for key,rs in groups.items():
  serving[key].append({"seed":d["seed"],"speedup":statistics.median(r["speedup"] for r in rs),
   "baseline_ms":statistics.median(r["baseline_ms"] for r in rs),"candidate_ms":statistics.median(r["candidate_ms"] for r in rs),
   "aa_max":max(r["aa"] for r in rs),"n":len(rs),"path":str(path.relative_to(ROOT))})
srows=[]
for (B,cand,metric),rs in sorted(serving.items()):
 srows.append({"B":B,"candidate":cand,"metric":metric,"baseline_ms":statistics.median(r["baseline_ms"] for r in rs),
  "candidate_ms":statistics.median(r["candidate_ms"] for r in rs),"speedup":gm([r["speedup"] for r in rs]),
  "process_min":min(r["speedup"] for r in rs),"process_max":max(r["speedup"] for r in rs),
  "aa_max":max(r["aa_max"] for r in rs),"aa_pass":max(r["aa_max"] for r in rs)<=.05,"processes":len(rs),"per_process":rs})
result={"cold":rows,"serving":srows,
 "bandwidth_boundary":"minimum logical state read+write / complete operator wall, NOT PMU DRAM bytes",
 "decode_kernel_metric":"N/A for vertical fusion, no independently timed recurrence-only wall boundary"}
(DEST/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
for label,data in (("cold",rows),("serving",srows)):
 if data:
  fields=[k for k in data[0] if k!="per_process"]
  with (DEST/(label+".csv")).open("w") as f:
   w=csv.DictWriter(f,fields);w.writeheader()
   for row in data:w.writerow({k:v for k,v in row.items() if k in fields})
for r in rows:
 if (r["baseline"],r["candidate"]) in (("Legacy","Base"),("Base","FuseAlg2"),("Base","FuseRow1"),("Base","Alg2"),("FuseAlg2","Team64")):
  print("COLD",r["wait_policy"],r["B"],r["baseline"],r["candidate"],round(r["baseline_ms"],4),round(r["candidate_ms"],4),round(r["speedup"],4),
   "range",round(r["process_min"],4),round(r["process_max"],4),"AA",round(r["aa_max"],3),r["processes"],flush=True)
for r in srows:print("SERVING",r["B"],r["metric"],round(r["speedup"],5),"AA",round(r["aa_max"],3),r["processes"],flush=True)
