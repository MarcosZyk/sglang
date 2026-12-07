"""Aggregate same-load A/C/A ratios; separate incomplete matrices. Docker only."""
from pathlib import Path
import collections,csv,json,math,statistics
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
DEST=ROOT/"reports/kda_system/prefill_paper_20261203"
cfg=json.loads((HERE/"config.json").read_text())
paths=sorted((DEST/"serving").glob("main_*/status.json"))
complete=[(p,json.loads(p.read_text())) for p in paths if json.loads(p.read_text()).get("complete")]
progress={"completed_loads":len(complete),"expected_loads":3,
 "loads":[{"path":str(p),"complete":json.loads(p.read_text()).get("complete"),
 "pairs":len(json.loads(p.read_text()).get("pairs",[]))} for p in paths]}
(DEST/"progress.json").write_text(json.dumps(progress,indent=2)+"\n")
if len(complete)!=3:
 print("PAPER_MATRIX_INCOMPLETE",progress,flush=True);raise SystemExit(0)
assert sorted(d["seed"] for _,d in complete)==cfg["model_load_seeds"]
groups=collections.defaultdict(list)
metrics=cfg["primary_metrics"]+[cfg["service_metric"]]
for path,d in complete:
 assert d["config"]==cfg
 assert len(d["pairs"])==len(cfg["lengths"])*len(cfg["contrasts"])*cfg["rounds"]
 raw={r["arm"]:r for r in d["rows"]};local=collections.defaultdict(list)
 for pair in d["pairs"]:
  a,c,b=[raw[arm] for arm in pair["arms"]]
  for metric in metrics:
   av,cv,bv=[r["metrics"][metric] for r in (a,c,b)];base=(av+bv)/2
   local[(pair["length"],pair["baseline"],pair["candidate"],metric)].append(
    {"round":pair["round"],"baseline_ms":base,"candidate_ms":cv,"speedup":base/cv,"aa":abs(av-bv)/base,"arms":pair["arms"]})
 for key,rs in local.items():
  assert len(rs)==cfg["rounds"]
  groups[key].append({"seed":d["seed"],"speedup":statistics.median(r["speedup"] for r in rs),
   "baseline_ms":statistics.median(r["baseline_ms"] for r in rs),"candidate_ms":statistics.median(r["candidate_ms"] for r in rs),
   "aa_max":max(r["aa"] for r in rs),"triplets":rs,"status":str(path.relative_to(DEST))})
gm=lambda xs:math.exp(statistics.mean(math.log(x) for x in xs))
rows=[]
for (L,baseline,candidate,metric),processes in sorted(groups.items()):
 assert len(processes)==3
 aa=max(r["aa_max"] for r in processes)
 rows.append({"length":L,"baseline":baseline,"candidate":candidate,"metric":metric,
  "baseline_ms":statistics.median(r["baseline_ms"] for r in processes),
  "candidate_ms":statistics.median(r["candidate_ms"] for r in processes),
  "speedup":gm([r["speedup"] for r in processes]),"process_min":min(r["speedup"] for r in processes),
  "process_max":max(r["speedup"] for r in processes),"aa_max":aa,"aa_pass":aa<=cfg["aa_gate"],
  "loads":3,"triplets":9,"per_process":processes})
result={"complete":True,"config":cfg,"rows":rows,"model_loads":3,"main_requests":sum(len(d["rows"]) for _,d in complete),
 "parity":{str(d["seed"]):d["parity"] for _,d in complete},
 "matrix_gm":{metric:gm([r["speedup"] for r in rows if r["baseline"]=="G" and r["candidate"]=="S3" and r["metric"]==metric]) for metric in metrics},
 "statistic":"median triplet ratio within each load; geometric mean across three independent loads",
 "absolute_statistic":"median of per-load median paired baseline/candidate milliseconds",
 "range":"minimum/maximum per-load ratio; not a confidence interval"}
(DEST/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
fields=[k for k in rows[0] if k!="per_process"]
for name,data in (("all_contrasts.csv",rows),("prefill_main.csv",[r for r in rows if r["baseline"]=="G" and r["candidate"]=="S3"]),
                 ("ablation.csv",[r for r in rows if (r["baseline"],r["candidate"])!=("G","S3")])):
 with (DEST/name).open("w",newline="") as f:
  w=csv.DictWriter(f,fields,lineterminator="\n");w.writeheader()
  w.writerows({k:v for k,v in r.items() if k in fields} for r in data)
for r in rows:
 if r["baseline"]=="G" and r["candidate"]=="S3":
  print("PAPER_RESULT",r["length"],r["metric"],round(r["speedup"],4),"AA",round(r["aa_max"],4),flush=True)
print("PAPER_MATRIX_GM",result["matrix_gm"],flush=True)
