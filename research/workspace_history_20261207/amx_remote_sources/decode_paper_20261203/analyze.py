"""Recompute the exact two-level paper table from same-cohort traces. Docker only."""
from pathlib import Path
import ast,collections,csv,hashlib,json,math,statistics,sys,tarfile,datetime
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent;DEST=ROOT/"reports/kda_system/decode_paper_20261203"
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
gm=lambda xs:math.exp(statistics.mean(math.log(x) for x in xs))
campaign=read(DEST/"campaign_runs.json");assert campaign["complete"]
statuses=[(DEST/p,read(DEST/p)) for p in campaign["runs"]]
main=[(p,d) for p,d in statuses if not d["pilot"]];assert len(main)==3 and sorted(d["seed"] for p,d in main)==[0,1,2]
receipt=read(ROOT/".cache/torch_extensions/kda_decode_custom_20261202/receipt.json")
assert sha(ROOT/"research/kda_system/decode_custom_20261202/decode.cpp")==receipt["source_sha256"]
assert sha(ROOT/".cache/torch_extensions/kda_decode_custom_20261202/kda_decode_custom_20261202.so")==receipt["binary_sha256"]
extended=read(DEST/"validation_64step.json");assert extended["complete"] and extended["count"]==60 and extended["native_receipt"]==receipt
prior=[read(ROOT/f"reports/kda_system/decode_custom_20261202/validation_{seed}.json") for seed in (31,32,33)]
assert all(d["complete"] and d["receipt"]==receipt for d in prior)
groups=collections.defaultdict(list);paired=[];nrequests=0;ncalls=0
cpuset=None;inputsha=None;workers=[]
for p,d in main:
 assert d["complete"] and d["batches"]==[1,2,4,8,16] and d["rounds"]==3 and d["output_tokens"]==64
 assert len(d["rows"])==45 and len(d["pairs"])==15 and not d["detail_rows"] and all(d["parity"].values())
 assert d["receipt"]==receipt and d["input_length"]==128
 for name in ("run_serving.py","runtime_study.py","decode_route.py","prepare.py","run_campaign.py"):
  assert sha(HERE/name)==d["source_sha256"][name],(name,p)
 if inputsha is None:inputsha=d["source_ids_sha256"]
 assert inputsha==d["source_ids_sha256"]
 traces=collections.defaultdict(list)
 for line in (p.parent/"layer_trace.jsonl").read_text().splitlines():
  if line.strip():
   x=json.loads(line);traces[x["arm"]].append(x)
 raw={r["arm"]:r for r in d["rows"]};counter_set=set()
 for r in d["rows"]:
  B=r["B"];cs=traces[r["arm"]];pre=[x for x in cs if x["mode"]=="EXTEND"];dec=[x for x in cs if x["mode"]=="DECODE"]
  assert len(dec)==r["decode_steps"]==63 and r["coverage"]["decode_batches"]==[B]*63
  assert sum(x["tokens"] for x in pre)==B*128
  assert [x["mode"] for x in cs]==["EXTEND"]*len(pre)+["DECODE"]*63
  assert all(x["tokens"]==x["batch_size"]==B and x["layer_id"]==1 and x["operator_calls"]==1 and not x["detail"] for x in dec)
  assert all(x["decode_timing_boundary"]=="complete_operator_only" for x in dec)
  assert abs(sum(x["operator_wall_ms"] for x in dec)-r["decode_operator_ms"])<1e-8
  assert abs(sum(x["layer_ms"] for x in dec)-r["metrics"]["decode_layer_ms"])<1e-8
  assert all(len(ids)==64 for ids in r["output_ids"]) and len(r["requests"])==B
  assert r["workspace_counters_start"]==r["workspace_counters_end"]
  counter_set.add(json.dumps(r["workspace_counters_start"],sort_keys=True))
  w=r["workers"];assert w["threads"]==64 and all(n==1 for n in w["worker_affinity_counts"])
  assert sorted(w["worker_cpus"])==sorted(d["affinity"]["worker_cpus"])
  if cpuset is None:cpuset=set(w["worker_cpus"])
  assert cpuset==set(w["worker_cpus"]) and len(cpuset)==64
  assert all(x["workers"]==w for x in dec)
  workers.append(w);nrequests+=B;ncalls+=len(dec)
 assert len(counter_set)==1,"Workspace changed after all-batch warmup"
 for pair in d["pairs"]:
  a,c,b=[raw[arm] for arm in pair["arms"]]
  assert a["variant"]==b["variant"]=="Base" and c["variant"]=="FuseRow1"
  assert a["output_ids"]==b["output_ids"]==c["output_ids"]
  for metric in ("kernel","layer"):
   av=a["decode_operator_ms"] if metric=="kernel" else a["metrics"]["decode_layer_ms"]
   bv=b["decode_operator_ms"] if metric=="kernel" else b["metrics"]["decode_layer_ms"]
   cv=c["decode_operator_ms"] if metric=="kernel" else c["metrics"]["decode_layer_ms"]
   r={"seed":d["seed"],"B":pair["B"],"round":pair["round"],"metric":metric,
    "baseline_ms_per_step":(av+bv)/2/63,"candidate_ms_per_step":cv/63,"speedup":(av+bv)/2/cv,
    "aa":abs(av-bv)/((av+bv)/2),"status":str(p.relative_to(DEST)),"arms":pair["arms"],
    "baseline_kernel_share":statistics.mean(x["decode_operator_ms"]/x["metrics"]["decode_layer_ms"] for x in (a,b)),
    "candidate_kernel_share":c["decode_operator_ms"]/c["metrics"]["decode_layer_ms"]}
   paired.append(r)
 # Aggregate each batch once per load.
 for B in d["batches"]:
  for metric in ("kernel","layer"):
   rs=[r for r in paired if r["seed"]==d["seed"] and r["B"]==B and r["metric"]==metric]
   assert len(rs)==3
   groups[(B,metric)].append({"seed":d["seed"],"speedup":statistics.median(r["speedup"] for r in rs),
    "baseline_ms_per_step":statistics.median(r["baseline_ms_per_step"] for r in rs),
    "candidate_ms_per_step":statistics.median(r["candidate_ms_per_step"] for r in rs),
    "aa_max":max(r["aa"] for r in rs),
    "baseline_kernel_share":statistics.median(r["baseline_kernel_share"] for r in rs),
    "candidate_kernel_share":statistics.median(r["candidate_kernel_share"] for r in rs)})
topology=[]
for cpu in sorted(cpuset):
 p=Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
 topology.append({"cpu":cpu,"package":int((p/"physical_package_id").read_text()),"core":int((p/"core_id").read_text())})
assert len({(x["package"],x["core"]) for x in topology})==64
rows=[]
for (B,metric),rs in sorted(groups.items()):
 assert len(rs)==3
 rows.append({"B":B,"metric":metric,"baseline_ms_per_step":statistics.median(r["baseline_ms_per_step"] for r in rs),
  "candidate_ms_per_step":statistics.median(r["candidate_ms_per_step"] for r in rs),
  "speedup":gm([r["speedup"] for r in rs]),"process_min":min(r["speedup"] for r in rs),"process_max":max(r["speedup"] for r in rs),
  "aa_max":max(r["aa_max"] for r in rs),"aa_pass":max(r["aa_max"] for r in rs)<=.05,
  "baseline_kernel_share":statistics.median(r["baseline_kernel_share"] for r in rs),
  "candidate_kernel_share":statistics.median(r["candidate_kernel_share"] for r in rs),"per_process":rs})
assert nrequests==837 and ncalls==8505 and len(paired)==90
summary={"complete":True,"rows":rows,"paired":paired,
 "kernel_gm":gm([r["speedup"] for r in rows if r["metric"]=="kernel"]),
 "layer_gm":gm([r["speedup"] for r in rows if r["metric"]=="layer"]),
 "aa_failed_cells":sum(not r["aa_pass"] for r in rows),"loads":3,"cohorts":135,"triplets":45,"requests":nrequests,"decode_forwards":ncalls,
 "topology":topology,"input_sha256":inputsha,"native_receipt":receipt,
 "metric_note":"kernel = complete decode operator including dispatch; recurrence-only remains N/A"}
(DEST/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
fields=[k for k in rows[0] if k!="per_process"]
with (DEST/"decode_main.csv").open("w") as f:
 w=csv.DictWriter(f,fields);w.writeheader();w.writerows({k:r[k] for k in fields} for r in rows)
with (DEST/"paired.json").open("w") as f:json.dump(paired,f,indent=2);f.write("\n")
for p in HERE.rglob("*.py"):
 if "__pycache__" not in p.parts:ast.parse(p.read_text(),filename=str(p))
check={"complete":True,"geometry_verified":True,"source_binary_verified":True,"worker_physical_cores_verified":64,
 "output_ids_parity":True,"zero_steady_decode_workspace_growth":True,"validation_64step_records":60,
 "prior_independent_validation_records":sum(d["count"] for d in prior),
 "aa_failed_cells":summary["aa_failed_cells"],"performance_status":"Observed; every failed A/A cell remains diagnostic.",
 "loads":3,"main_cohorts":135,"main_requests":837,"main_decode_forwards":8505,"native_receipt":receipt,
 "worker_wait_policies":sorted(set(w["OMP_WAIT_POLICY"] for w in workers)),
 "source_sha256":{str(p.relative_to(HERE)):sha(p) for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts}}
(DEST/"publication_check.json").write_text(json.dumps(check,indent=2)+"\n")
print("DECODE_PAPER_CHECK_COMPLETE",summary["kernel_gm"],summary["layer_gm"],summary["aa_failed_cells"],flush=True)
