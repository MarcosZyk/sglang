"""Direct unfiltered Stage0 pairing under the explicitly authorized 10% rule."""
from pathlib import Path
import argparse,csv,hashlib,json,math,statistics
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent
REQUIRED={"prefill8k_G_S3":("prefill_kernel_ms","layer1_ms"),
 "decodeB1_Base_FuseRow1":("decode_operator_ms","layer1_ms"),
 "decodeB4_Base_FuseRow1":("decode_operator_ms","layer1_ms")}
def analyze(root):
 root=Path(root);policy=json.loads((HERE/"quality_policy.json").read_text());limit=policy["max_aa_pct"]
 records=[];loads=[];parity={};input_by_case={};main_requests=windows=0
 for folder in sorted(root.glob("load[0-9]*")):
  status=json.loads((folder/"status.json").read_text());loads.append(status)
  raw=[json.loads(s) for s in (folder/"raw_samples.jsonl").read_text().splitlines()]
  indexed={r["sample"]:r for r in raw};assert len(indexed)==len(raw)
  main=[r for r in raw if r["phase"]=="main"];main_requests+=len(main)
  for r in raw:
   assert r["workers"]["threads"]==64 and r["workers"]["prefix32_domain_counts"]==[11,11,10]
   assert all(n==1 for n in r["workers"]["worker_affinity_counts"])
   requested=[range(8,40),range(48,80),range(88,120)]
   cpus=[requested[i%3][i//3] for i in range(64)]
   assert r["workers"]["worker_cpus"]==cpus
   assert r["coverage"]["cached_tokens"]==0
   if r["job"]["kind"]=="decode":assert r["coverage"]["extend"]==1 and r["coverage"]["decode"]==63 and r["coverage"]["input_length"]==128
   else:assert r["coverage"]["extend"]==1 and r["coverage"]["decode"]==0 and r["coverage"]["input_length"]==8192
   parity.setdefault(r["input_sha256"],set()).add(r["output_sha256"])
   input_by_case.setdefault(r["case"],set()).add(r["input_sha256"])
   if r["phase"]=="main":
    windows+=len(r["workspace_delta"])
    assert all(v==0 for delta in r["workspace_delta"] for v in delta.values())
  used=[]
  for pair in status["pairs"]:
   assert [arm["role"] for arm in pair["arms"]]==["A1","C","A2"]
   assert pair["arms"][0]["variant"]==pair["arms"][2]["variant"]
   assert all(len(arm["samples"])==5 for arm in pair["arms"])
   used.extend(k for arm in pair["arms"] for k in arm["samples"])
   arms=[[indexed[k] for k in arm["samples"]] for arm in pair["arms"]]
   assert all(r["case"]==pair["case"] and r["phase"]=="main" for arm in arms for r in arm)
   for metric in arms[0][0]["metrics"]:
    x,c,y=[statistics.median(r["metrics"][metric] for r in arm) for arm in arms]
    assert min(x,c,y)>0
    records.append({"case":pair["case"],"metric":metric,"load":status["load"],"round":pair["round"],
     "baseline":pair["arms"][0]["variant"],"candidate":pair["arms"][1]["variant"],
     "A1_ms":x,"C_ms":c,"A2_ms":y,"ratio":.5*(x+y)/c,"aa_pct":200*abs(x-y)/(x+y)})
  assert len(used)==len(set(used))
  if status["complete"]:assert len(main)==225 and len(status["pairs"])==15 and set(used)=={r["sample"] for r in main}
 assert all(len(values)==1 for values in parity.values())
 assert all(len(values)==1 for values in input_by_case.values())
 rows=[]
 for case,metric in sorted({(r["case"],r["metric"]) for r in records}):
  selected=[r for r in records if (r["case"],r["metric"])==(case,metric)]
  per_load=[]
  for load in sorted({r["load"] for r in selected}):
   items=[r for r in selected if r["load"]==load]
   per_load.append({"load":load,"pairs":len(items),"ratio":statistics.median(r["ratio"] for r in items),
    "baseline_ms":statistics.median(r[k] for r in items for k in ("A1_ms","A2_ms")),
    "candidate_ms":statistics.median(r["C_ms"] for r in items)})
  aa=[r["aa_pct"] for r in selected]
  rows.append({"case":case,"metric":metric,"baseline":selected[0]["baseline"],"candidate":selected[0]["candidate"],
   "baseline_ms":statistics.median(r["baseline_ms"] for r in per_load),"candidate_ms":statistics.median(r["candidate_ms"] for r in per_load),
   "paired_gm":math.exp(statistics.mean(math.log(r["ratio"]) for r in per_load)),
   "load_min":min(r["ratio"] for r in per_load),"load_max":max(r["ratio"] for r in per_load),
   "median_aa_pct":statistics.median(aa),"max_aa_pct":max(aa),
   "passed_pairs_10pct":sum(v<=limit for v in aa),"passed_pairs_5pct":sum(v<=5 for v in aa),"total_pairs":len(aa),
   "accepted_10pct":max(aa)<=limit,"original_stage0_gate":max(aa)<=5 and statistics.median(aa)<=2,"per_load":per_load})
 required=[r for r in rows if r["metric"] in REQUIRED[r["case"]]]
 complete=len(loads)==3 and all(s["complete"] for s in loads)
 required_shape=len(required)==6 and all(r["total_pairs"]==15 and len(r["per_load"])==3 for r in required)
 numeric=[]
 for n in range(3):
  path=root/f"numeric_load{n}.json"
  if not path.exists():continue
  result=json.loads(path.read_text());assert result["complete"] and result["records"]
  assert all(e["finite"] for r in result["records"] for e in r["errors"])
  for r in result["records"]:
   if r["reference"] in ("frozen_paper","S1_same_algorithm"):assert all(e["bitwise"] for e in r["errors"])
   if r.get("scope")=="formal main prefill" or r.get("steps")==64:assert all(e["nrms"]<.02 for e in r["errors"])
  numeric.append({"load":n,"source":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"complete":True})
 accepted=complete and required_shape and len(numeric)==3 and all(r["accepted_10pct"] for r in required)
 result={"complete_three_loads":complete,"policy":policy,"stage0_measurement_gate_pass":accepted,
  "publication_accepted":False,"publication_scope":"Stage0 only; EXP-1 through EXP-5 are not certified by this gate.",
  "pending_final_audit":"host isolation/restoration and source/image reconciliation",
  "main_requests":main_requests,"audited_forward_windows":windows,"token_parity":True,"input_parity":True,
  "workspace_growth_zero":True,"pool_miss_zero":True,"numeric":numeric,"rows":rows,"required":required,"pairs":records,
  "load_status":[{"load":s["load"],"complete":s["complete"],"error":s.get("error")} for s in loads]}
 (root/"paired.json").write_text(json.dumps(result,indent=2)+"\n")
 if rows:
  with (root/"summary.csv").open("w",newline="") as f:
   fields=[k for k in rows[0] if k!="per_load"];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
   for row in rows:w.writerow({k:row[k] for k in fields})
 return result
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("root");a=p.parse_args()
 result=analyze(a.root)
 for r in result["required"]:print("STAGE0_10PCT",r["case"],r["metric"],"AA",r["median_aa_pct"],r["max_aa_pct"],"accepted",r["accepted_10pct"],flush=True)
