"""Recompute paired statistics from complete unfiltered raw samples. Docker only."""
from pathlib import Path
import argparse,csv,json,math,statistics
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("root");p.add_argument("--stage0",action="store_true");p.add_argument("--allow-partial",action="store_true");args=p.parse_args()
ROOT=Path(args.root);records=[];parity={};loads=[]
for folder in sorted(ROOT.glob("load*")):
 s=json.loads((folder/"status.json").read_text())
 if s["config"].get("validation_only"):
  raise RuntimeError(("functional validation has no accepted latency statistics",folder))
 if not s["complete"] and not args.allow_partial:
  raise RuntimeError(("incomplete load",folder,s.get("error")))
 loads.append(s)
 raw=[json.loads(x) for x in (folder/"raw_samples.jsonl").read_text().splitlines()];index={r["sample"]:r for r in raw}
 for r in raw:
  k=r["input_sha256"]
  parity.setdefault(k,set()).add(r["output_sha256"])
  requested=list(map(int,s["environment"]["SGLANG_CPU_OMP_THREADS_BIND"].split(",")))
  assert r["workers"]["worker_cpus"]==requested
  assert r["workers"]["prefix32_domain_counts"]==[11,11,10]
  assert all(x==1 for x in r["workers"]["worker_affinity_counts"])
  if r["phase"]=="main":assert all(v==0 for d in r["workspace_delta"] for v in d.values())
 for pair in s["pairs"]:
  selected=[[index[x] for x in a["samples"]] for a in pair["arms"]]
  assert [a["role"] for a in pair["arms"]]==["A1","C","A2"]
  for metric in selected[0][0]["metrics"]:
   a,c,b=[statistics.median(r["metrics"][metric] for r in arm) for arm in selected]
   assert a>0 and b>0 and c>0
   records.append({"case":pair["case"],"metric":metric,"load":s["load"],"round":pair["round"],
    "baseline":pair["arms"][0]["variant"],"candidate":pair["arms"][1]["variant"],
    "A1":a,"C":c,"A2":b,"ratio":(.5*(a+b))/c,"aa_pct":100*abs(a-b)/(.5*(a+b))})
assert all(len(v)==1 for v in parity.values()),("CROSS_LOAD_TOKEN_PARITY",parity)
complete_loads=sum(s["complete"] for s in loads)
assert args.allow_partial or (len(loads)==3 and complete_loads==3),("three complete independent loads required",complete_loads)
rows=[]
for key in sorted({(r["case"],r["metric"]) for r in records}):
 subset=[r for r in records if (r["case"],r["metric"])==key]
 process=[];base=[];cand=[]
 for n in sorted({r["load"] for r in subset}):
  x=[r for r in subset if r["load"]==n];assert args.allow_partial or len(x)==5,(key,n,len(x))
  process.append(statistics.median(r["ratio"] for r in x))
  base.append(statistics.median([r[k] for r in x for k in ("A1","A2")]))
  cand.append(statistics.median(r["C"] for r in x))
 aa=[r["aa_pct"] for r in subset];maxaa=max(aa);medaa=statistics.median(aa);passed=sum(x<=5 for x in aa)
 spread=max(process)/min(process)-1
 short=("1024" in key[0] or "B1_" in key[0]) and key[1] in ("prefill_kernel_ms","decode_operator_ms")
 exception=short and medaa<=2 and passed>=12 and spread<.05
 gate=maxaa<=5
 if args.stage0:gate=gate and medaa<=2
 row={"case":key[0],"metric":key[1],"baseline":subset[0]["baseline"],"candidate":subset[0]["candidate"],
 "baseline_ms":statistics.median(base),"candidate_ms":statistics.median(cand),
 "paired_gm":math.exp(statistics.mean(math.log(x) for x in process)),"load_min":min(process),"load_max":max(process),
 "median_aa_pct":medaa,"max_aa_pct":maxaa,"passed_pairs":passed,"total_pairs":len(aa),
 "strict_gate":gate,"short_exception":bool(exception and not gate),"load_ratios":process}
 rows.append(row)
(ROOT/"paired.json").write_text(json.dumps({"rows":rows,"pairs":records,"formula":"arm median, (A1+A2)/2/C, load median, 3-load GM",
 "aa_formula":"100*abs(A1-A2)/((A1+A2)/2)","complete_loads":complete_loads,"diagnostic_partial":args.allow_partial},indent=2)+"\n")
with (ROOT/"summary.csv").open("w",newline="") as f:
 fields=[k for k in rows[0] if k!="load_ratios"];writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
 for r in rows:writer.writerow({k:r[k] for k in fields})
required=[r for r in rows if r["metric"] in ("prefill_kernel_ms","decode_operator_ms","layer1_ms")]
quality={"complete_loads":complete_loads,"token_parity":True,"workspace_growth_zero":True,
 "stage0":args.stage0,"strict_pass":not args.allow_partial and complete_loads==3 and all(r["strict_gate"] for r in required),
 "all_metric_noise_pass":not args.allow_partial and complete_loads==3 and all(r["strict_gate"] or (not args.stage0 and r["short_exception"]) for r in rows),
 "publication_pass":False,
 "gates":required,"all_metrics":rows,"missing_audits":["numeric capture replay","host background analysis","source/image/model receipt reconciliation"]}
(ROOT/"publication_check.json").write_text(json.dumps(quality,indent=2)+"\n")
for r in required:print(r["case"],r["metric"],"x",round(r["paired_gm"],4),"AA median/max",round(r["median_aa_pct"],2),round(r["max_aa_pct"],2),"pass",r["strict_gate"],flush=True)
if args.stage0 and not quality["strict_pass"]:raise SystemExit(2)
