"""Summarize all screening and independent confirmation without dropping noisy pairs."""
from pathlib import Path
import collections,csv,json,math,random,statistics
assert Path("/.dockerenv").exists()
from common import ROOT,HERE,sha
DEST=ROOT/"reports/kda_system/adaptive_core_20261204"
gm=lambda xs:math.exp(statistics.mean(math.log(x) for x in xs))
def load(pattern):return [json.loads(p.read_text()) for p in sorted(DEST.glob(pattern))]
def summarize(records):
 groups=collections.defaultdict(list)
 for x in records:
  assert x["complete"] and x["zero_warm_scratch_growth"] and x["zero_pool_misses"]
  for r in x["pairs"]:groups[(x["cores"],r["variant"])].append((x,r))
 rows=[]
 for (n,name),pairs in sorted(groups.items()):
  by_seed=collections.defaultdict(list)
  for x,r in pairs:by_seed[x["seed"]].append(r)
  per=[]
  for seed,rs in sorted(by_seed.items()):
   per.append({"seed":seed,"baseline_ms":statistics.median(r["baseline_ms"] for r in rs),
    "candidate_ms":statistics.median(r["candidate"]["median_ms"] for r in rs),
    "speedup":statistics.median(r["speedup"] for r in rs),"aa_max":max(r["aa_relative"] for r in rs)})
  profiles=[p for x in records if x["cores"]==n for p in x["profiles"] if p["variant"]==name]
  frozen_profiles=[p for x in records if x["cores"]==n for p in x["profiles"] if p["variant"]=="frozen"]
  rows.append({"cores":n,"variant":name,"baseline_ms":statistics.median(r["baseline_ms"] for r in per),
   "candidate_ms":statistics.median(r["candidate_ms"] for r in per),"speedup":gm([r["speedup"] for r in per]),
   "process_min":min(r["speedup"] for r in per),"process_max":max(r["speedup"] for r in per),
   "aa_max":max(r["aa_max"] for r in per),"aa_pass":max(r["aa_max"] for r in per)<=.05,
   "pairs":len(pairs),"aa_passing_pairs":sum(r["aa_relative"]<=.05 for x,r in pairs),
   "consume_workers_min":min(p["workers_with_consume"] for p in profiles),
   "consume_workers_max":max(p["workers_with_consume"] for p in profiles),
   "prepare_chunks":sorted(set(p["prepare_chunks"] for p in profiles)),
   "consume_chunks":sorted(set(p["consume_chunks"] for p in profiles)),
   "baseline_prepare_worker_wall_sum_ms":statistics.median(p["prepare_worker_wall_sum_ms"] for p in frozen_profiles),
   "baseline_consume_worker_wall_sum_ms":statistics.median(p["consume_worker_wall_sum_ms"] for p in frozen_profiles),
   "prepare_worker_wall_sum_ms":statistics.median(p["prepare_worker_wall_sum_ms"] for p in profiles),
   "consume_worker_wall_sum_ms":statistics.median(p["consume_worker_wall_sum_ms"] for p in profiles),
   "idle_scan_fraction":statistics.median(p["idle_scan_fraction"] for p in profiles if p["idle_scan_fraction"] is not None) if any(p["idle_scan_fraction"] is not None for p in profiles) else None,
   "team_wait_worker_wall_sum_ms":statistics.median(p["team_wait_worker_wall_sum_ms"] for p in profiles if p.get("team_wait_worker_wall_sum_ms") is not None) if any(p.get("team_wait_worker_wall_sum_ms") is not None for p in profiles) else None,
   "per_process":per})
 return rows
screen=load("screen_c*_seed*.json")+load("team_screen_c*_seed*.json")
screen_rows=summarize(screen)
confirm=load("final_confirm_c*_seed*.json")
rows=summarize(confirm) if confirm else []
result={"complete":bool(confirm),"scope":"B1/T16384/H32/D128 recurrence-only replay, fixed C32/W8, same-core frozen S3; all timings on AMX Docker. Separate profile adds overhead; wall-phase sums include memory stalls. Three independent processes per core. No sample filtering.",
 "screen":screen_rows,"confirm":rows,
 "validation":json.loads((DEST/"validation.json").read_text())["complete"],
 "team_validation":json.loads((DEST/"team_validation.json").read_text())["complete"] if (DEST/"team_validation.json").exists() else None}
graph=load("graph_c*_seed*.json");graph_rows=[]
for n in (32,48,64,80):
 rs=[x for x in graph if x["cores"]==n]
 if not rs:continue
 assert len(rs)==3
 per=[{"seed":x["seed"],"baseline_ms":statistics.median(p["baseline_ms"] for p in x["pairs"]),
  "candidate_ms":statistics.median(p["candidate"]["median_ms"] for p in x["pairs"]),
  "speedup":statistics.median(p["speedup"] for p in x["pairs"]),"aa_max":max(p["aa_relative"] for p in x["pairs"])} for x in rs]
 phases=[p for x in rs for p in x["phases"]]
 graph_rows.append({"cores":n,"variant":rs[0]["variant"],
  "baseline_ms":statistics.median(p["baseline_ms"] for p in per),
  "candidate_ms":statistics.median(p["candidate_ms"] for p in per),"speedup":gm([p["speedup"] for p in per]),
  "process_min":min(p["speedup"] for p in per),"process_max":max(p["speedup"] for p in per),
  "aa_max":max(p["aa_max"] for p in per),"aa_pass":max(p["aa_max"] for p in per)<=.05,
  "baseline_recurrence_ms":statistics.median(p["recurrence_ms"] for p in phases if p["variant"]=="baseline"),
  "candidate_recurrence_ms":statistics.median(p["recurrence_ms"] for p in phases if p["variant"]!="baseline"),
  "all_graph_numerics_bitwise":all(all(c[k] for k in ("output_bitwise","state_bitwise","conv_state_bitwise")) for x in rs for c in x["checks"]),
  "per_process":per})
result["graph"]=graph_rows
result["complete"]=len(confirm)==12 and len(graph)==12
(DEST/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
for tag,table in (("screen",screen_rows),("confirm",rows),("graph",graph_rows)):
 if not table:continue
 keys=[k for k in table[0] if k!="per_process"]
 with (DEST/f"{tag}.csv").open("w") as f:
  w=csv.DictWriter(f,keys);w.writeheader();w.writerows({k:r[k] for k in keys} for r in table)
print("ADAPTIVE_SUMMARY",json.dumps({"screen":[{k:r[k] for k in ("cores","variant","speedup","aa_max")} for r in screen_rows],"confirm":rows}),flush=True)
