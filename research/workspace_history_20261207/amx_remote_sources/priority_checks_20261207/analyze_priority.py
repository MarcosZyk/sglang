"""Direct pairing, geometry and correctness audit; noise never aborts collection."""
from pathlib import Path
import csv,hashlib,json,math,statistics
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent;CLEAN=HERE.parent/"paper_clean_20261207"
def digest(v):return hashlib.sha256(json.dumps(v,separators=(",",":")).encode()).hexdigest()
def analyze(root,config):
 root=Path(root);jobs={j["id"]:j for j in config["jobs"]};P=config["cores"]
 domains=[range(8,40),range(48,80),range(88,120)]
 cpus=[domains[i%3][i//3] for i in range(P)]
 inputs=json.loads((CLEAN/"inputs/prefill_ids.json").read_text())
 natural=json.loads((CLEAN/"inputs/natural_ids.json").read_text())
 prompts=json.loads((CLEAN/"inputs/prompts_b16.json").read_text())
 records=[];load_status=[];parity={};input_parity={};main_count=windows=0;numeric=[]
 for folder in sorted(root.glob("load[0-9]*")):
  status=json.loads((folder/"status.json").read_text());load_status.append(status)
  assert status["config"]==config
  raw=[json.loads(x) for x in (folder/"raw_samples.jsonl").read_text().splitlines()]
  indexed={r["sample"]:r for r in raw};assert len(indexed)==len(raw)
  main=[r for r in raw if r["phase"]=="main"];main_count+=len(main)
  for r in raw:
   j=jobs[r["case"]];assert r["case"]==r["job"]["id"]
   decode=j["kind"]=="decode";L=int(j.get("length",128));B=int(j.get("batch",1))
   ids=[p["input_ids"] for p in prompts[:B]] if decode else [(natural if j.get("natural") else inputs)[str(L)]]
   assert all(len(x)==L for x in ids)
   if decode:assert len({digest(x) for x in ids})==B
   assert r["input_sha256"]==digest(ids)
   key=(j["kind"],L,B,bool(j.get("natural")));input_parity.setdefault(key,set()).add(r["input_sha256"])
   parity.setdefault(r["input_sha256"],set()).add(r["output_sha256"])
   assert r["workers"]["threads"]==P and r["workers"]["worker_cpus"]==cpus
   assert r["workers"]["prefix32_domain_counts"]==[11,11,10] and all(x==1 for x in r["workers"]["worker_affinity_counts"])
   env=r["workers"]["environment"]
   assert env["OMP_WAIT_POLICY"]=="ACTIVE" and env["OMP_THREAD_LIMIT"]==str(P) and env["OMP_PROC_BIND"]=="true"
   c=r["coverage"];assert c=={"extend":1,"decode":63 if decode else 0,"batch":B,"input_length":L,"cached_tokens":0}
   assert len(r["workspace_delta"])==(64 if decode else 1)
   if r["phase"]=="main":
    windows+=len(r["workspace_delta"])
    assert all(v==0 for d in r["workspace_delta"] for v in d.values())
   clocks=r["request_clocks"];assert len(clocks)==B and len({c["rid"] for c in clocks})==B
   for c in clocks:assert abs(c["e2e_ms"]-c["ttft_ms"]-c["decode_e2e_ms"])<1e-7
   rank=sorted(clocks,key=lambda c:(c["e2e_ms"],c["rid"]))
   middle=rank[B//2:B//2+1] if B%2 else rank[B//2-1:B//2+1]
   assert [c["rid"] for c in middle]==r["e2e_middle_rids"]
   for m,k in (("e2e_prefill_ms","ttft_ms"),("e2e_decode_ms","decode_e2e_ms"),("e2e_total_ms","e2e_ms")):
    assert abs(r["metrics"][m]-statistics.mean(c[k] for c in middle))<1e-7
  used=[];counts={}
  for pair in status["pairs"]:
   j=jobs[pair["case"]];counts[pair["case"]]=counts.get(pair["case"],0)+1
   assert [a["role"] for a in pair["arms"]]==["A1","C","A2"]
   assert [a["variant"] for a in pair["arms"]]==[j["contrast"][0],j["contrast"][1],j["contrast"][0]]
   assert all(len(a["samples"])==j.get("samples_per_arm",config["samples_per_arm"]) for a in pair["arms"])
   used.extend(k for a in pair["arms"] for k in a["samples"])
   arms=[[indexed[k] for k in a["samples"]] for a in pair["arms"]]
   assert all(r["phase"]=="main" and r["case"]==pair["case"] for a in arms for r in a)
   for metric in arms[0][0]["metrics"]:
    x,c,y=[statistics.median(r["metrics"][metric] for r in a) for a in arms]
    if metric=="e2e_decode_ms" and j["kind"]=="prefill":
     assert x==c==y==0;continue
    assert min(x,c,y)>0,(pair,metric,x,c,y)
    records.append({"case":pair["case"],"cores":P,"metric":metric,"load":status["load"],"round":pair["round"],
      "baseline":j["contrast"][0],"candidate":j["contrast"][1],"A1_ms":x,"C_ms":c,"A2_ms":y,
      "ratio":.5*(x+y)/c,"aa_pct":200*abs(x-y)/(x+y)})
  assert len(used)==len(set(used))
  if status["complete"] and status["main_executed"]:
   assert counts=={k:j.get("pairs",config["pairs"]) for k,j in jobs.items()},counts
   assert set(used)=={r["sample"] for r in main}
  numeric_path=root/f"numeric_load{status['load']}.json"
  if numeric_path.exists():
   n=json.loads(numeric_path.read_text());assert n["complete"] and n["records"]
   for rec in n["records"]:
    assert all(e["finite"] for e in rec["errors"])
    if rec["reference"] in ("frozen_paper","S1_same_algorithm"):assert all(e["bitwise"] for e in rec["errors"])
    if rec.get("scope")=="formal main prefill" or rec.get("steps")==64:assert all(e["nrms"]<.02 for e in rec["errors"])
   numeric.append({"load":status["load"],"sha256":hashlib.sha256(numeric_path.read_bytes()).hexdigest(),"records":len(n["records"])})
 assert all(len(s)==1 for s in parity.values()) and all(len(s)==1 for s in input_parity.values())
 rows=[]
 for case,metric in sorted({(r["case"],r["metric"]) for r in records}):
  s=[r for r in records if (r["case"],r["metric"])==(case,metric)];per=[]
  for load in sorted({r["load"] for r in s}):
   v=[r for r in s if r["load"]==load]
   per.append({"load":load,"pairs":len(v),"ratio":statistics.median(r["ratio"] for r in v),
    "baseline_ms":statistics.median(r[k] for r in v for k in ("A1_ms","A2_ms")),"candidate_ms":statistics.median(r["C_ms"] for r in v)})
  aa=[r["aa_pct"] for r in s];j=jobs[case];L=j.get("length",128)
  rows.append({"case":case,"cores":P,"kind":j["kind"],"length":L,"batch":j.get("batch",1),"metric":metric,
   "baseline":s[0]["baseline"],"candidate":s[0]["candidate"],
   "baseline_ms":statistics.median(r["baseline_ms"] for r in per),"candidate_ms":statistics.median(r["candidate_ms"] for r in per),
   "paired_gm":math.exp(statistics.mean(math.log(r["ratio"]) for r in per)),"load_min":min(r["ratio"] for r in per),
   "load_max":max(r["ratio"] for r in per),"median_aa_pct":statistics.median(aa),"max_aa_pct":max(aa),
   "passed_pairs_5pct":sum(v<=5 for v in aa),"passed_pairs_10pct":sum(v<=10 for v in aa),"total_pairs":len(aa),
   "original_5pct_2pct_gate":max(aa)<=5 and statistics.median(aa)<=2,"per_load":per,
   "baseline_us_per_token":statistics.median(r["baseline_ms"] for r in per)*1000/L if j["kind"]=="prefill" else None,
   "candidate_us_per_token":statistics.median(r["candidate_ms"] for r in per)*1000/L if j["kind"]=="prefill" else None})
 complete=len(load_status)==3 and all(s["complete"] and s["main_executed"] for s in load_status) and len(numeric)==3
 result={"complete_three_loads":complete,"collection_complete":complete,"publication_accepted":False,
 "publication_scope":config.get("study"),"policy":json.loads((HERE/"quality_policy.json").read_text()),
 "main_requests":main_count,"audited_forward_windows":windows,"token_parity":True,"input_parity":True,
 "prompts_distinct":True,"workspace_growth_zero":True,"pool_miss_zero":True,"numeric":numeric,
 "rows":rows,"pairs":records,"load_status":[{"load":s["load"],"complete":s["complete"],"error":s.get("error")} for s in load_status]}
 (root/"paired.json").write_text(json.dumps(result,indent=2)+"\n")
 if rows:
  with (root/"summary.csv").open("w",newline="") as f:
   keys=[k for k in rows[0] if k!="per_load"];w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
   for r in rows:w.writerow({k:r[k] for k in keys})
 return result
