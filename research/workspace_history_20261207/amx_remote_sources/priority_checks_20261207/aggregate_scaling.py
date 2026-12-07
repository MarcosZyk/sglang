"""Aggregate three independent blocks; cross-core ratios use the same block."""
from pathlib import Path
import argparse,hashlib,json,math,statistics,csv
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent;BASE=Path("/workspace/reports/kda_system/priority_checks_20261207")
p=argparse.ArgumentParser();p.add_argument("--plan",required=True);p.add_argument("--out",required=True);a=p.parse_args()
plan=json.loads(Path(a.plan).read_text());assert len(plan["blocks"])==3
by={};checks=[];order=[]
from audit_session import audit
for block in plan["blocks"]:
 b=block["block"];assert b not in by;by[b]={}
 assert set(item["cores"] for item in block["sessions"])=={32,48,64,80}
 order.append({"block":b,"cores":[item["cores"] for item in block["sessions"]]})
 for item in block["sessions"]:
  P=item["cores"];config=json.loads((HERE/f"decode_scaling{P}.json").read_text())
  data,check=audit(BASE/item["run"],config,1)
  assert len(data["load_status"])==1 and data["load_status"][0]["load"]==b
  by[b][P]=data;checks.append({"run":item["run"],"check":check})
assert set(by)=={0,1,2}
# Token and prompt identity also agree across cores and process loads.
tokens={};prompts={}
for b,cores in by.items():
 for P,data in cores.items():
  item=next(s for s in plan["blocks"][b]["sessions"] if s["cores"]==P)
  raw=[json.loads(x) for x in (BASE/item["run"]/f"load{b}/raw_samples.jsonl").read_text().splitlines()]
  for r in raw:
   tokens.setdefault(r["case"],set()).add(r["output_sha256"]);prompts.setdefault(r["case"],set()).add(r["input_sha256"])
assert all(len(v)==1 for v in tokens.values()) and all(len(v)==1 for v in prompts.values())
rows=[];scaling=[]
for P in (32,48,64,80):
 ds=[by[b][P] for b in range(3)]
 for case,metric in sorted({(r["case"],r["metric"]) for r in ds[0]["rows"]}):
  rs=[next(r for r in d["rows"] if (r["case"],r["metric"])==(case,metric)) for d in ds]
  pairs=[r for d in ds for r in d["pairs"] if (r["case"],r["metric"])==(case,metric)]
  aa=[r["aa_pct"] for r in pairs]
  rows.append({"cores":P,"case":case,"batch":rs[0]["batch"],"metric":metric,
   "baseline_ms":statistics.median(r["baseline_ms"] for r in rs),"candidate_ms":statistics.median(r["candidate_ms"] for r in rs),
   "paired_gm":math.exp(statistics.mean(math.log(r["paired_gm"]) for r in rs)),
   "block_min":min(r["paired_gm"] for r in rs),"block_max":max(r["paired_gm"] for r in rs),
   "median_aa_pct":statistics.median(aa),"max_aa_pct":max(aa),"passed_pairs_5pct":sum(v<=5 for v in aa),
   "passed_pairs_10pct":sum(v<=10 for v in aa),"total_pairs":len(aa)})
  for arm,key in (("Base","baseline_ms"),("FuseRow1","candidate_ms")):
   ratios=[]
   for b in range(3):
    ref=next(r for r in by[b][32]["rows"] if (r["case"],r["metric"])==(case,metric))
    ratios.append(ref[key]/rs[b][key])
   scaling.append({"cores":P,"case":case,"batch":rs[0]["batch"],"metric":metric,"variant":arm,
    "vs32_gm":math.exp(statistics.mean(math.log(x) for x in ratios)),"block_min":min(ratios),"block_max":max(ratios),"block_ratios":ratios,
    "scope":"Same-block separately loaded processes, not a same-process A/C/A cross-core comparison."})
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
result={"complete":True,"publication_accepted":True,"scope":"B1/B4 decode Base/FuseRow1, four core budgets, three replicate blocks only.",
 "main_requests":sum(d["main_requests"] for c in by.values() for d in c.values()),
 "audited_forward_windows":sum(d["audited_forward_windows"] for c in by.values() for d in c.values()),
 "token_parity_across_cores":True,"input_parity_across_cores":True,"execution_order":order,"rows":rows,"scaling":scaling,"sessions":checks}
(out/"paired.json").write_text(json.dumps(result,indent=2)+"\n")
for name,rs in (("summary",rows),("scaling",scaling)):
 with (out/f"{name}.csv").open("w",newline="") as f:
  keys=[k for k in rs[0] if k!="block_ratios"];w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows({k:r[k] for k in keys} for r in rs)
(out/"publication_check.json").write_text(json.dumps({k:v for k,v in result.items() if k not in ("rows","scaling")},indent=2)+"\n")
print("DECODE_SCALING_AGGREGATE_COMPLETE",result["main_requests"],flush=True)
