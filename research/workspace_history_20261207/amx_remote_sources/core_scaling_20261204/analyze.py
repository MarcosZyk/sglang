"""Audit same-request clocks and report same-core gains plus scaling against 32 cores."""
from pathlib import Path
import ast,collections,csv,hashlib,json,math,statistics
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent;DEST=ROOT/"reports/kda_system/core_scaling_20261204"
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
CFG=read(HERE/"config.json");campaign=read(DEST/"campaign_runs.json");assert campaign["complete"]
numeric=read(DEST/"numerical_validation.json");assert numeric["complete"]
if "prefill" in CFG["phases"]:
 assert numeric["capture_sha256"]==sha(DEST/"captures"/("L"+str(CFG["prefill_length"])+".pt")),"Final capture provenance mismatch"
binding=read(DEST/"binding_validation.json");assert binding["complete"]
recreation=read(DEST/"pool_recreation_validation.json");assert recreation["complete"]
assert all(r["recreated_binding_valid"] for r in recreation["records"] if r["mode"]=="places")
bootstrap=read(DEST/"bootstrap_validation.json");assert bootstrap["complete"] and len(bootstrap["records"])==4
plugin=read(DEST/"plugin_validation.json");assert plugin["complete"] and len(plugin["records"])==4
manifest=read(HERE/"frozen_inputs/manifest.json")
for rel,digest in manifest.items():
 if rel=="binding_source":assert sha(HERE/"binding.cpp")==digest
 elif rel=="binding_binary":assert sha(ROOT/".cache/experiment_build/core_scaling_20261204/binding.so")==digest
 else:assert sha(ROOT/rel)==digest,rel
for rel,digest in read(HERE/"frozen_geometry/manifest.json").items():
 assert sha(ROOT/rel)==digest,rel
statuses=[(DEST/p,read(DEST/p)) for p in campaign["runs"]]
main=[(p,d) for p,d in statuses if not d["pilot"]];assert len(main)==3*len(CFG["cores"]) and {(d["seed"],d["cores"]) for p,d in main}=={(seed,n) for seed in CFG["seeds"] for n in CFG["cores"]}
gm=lambda xs:math.exp(statistics.mean(math.log(x) for x in xs))
groups=collections.defaultdict(list);paired=[];loads={};nrequests=0;decode_steps=0;prefill_calls=0;inputs=None;parity={}
for p,d in main:
 assert d["complete"] and d["config"]==CFG and d["native_manifest"]==manifest
 cpus=d["launch_workers"]["worker_cpus"]
 assert d["frozen_env"]["OMP_PLACES"]==",".join("{"+str(c)+"}" for c in sorted(cpus))
 assert d["frozen_env"]["OMP_PROC_BIND"]=="true" and int(d["frozen_env"]["OMP_THREAD_LIMIT"])==d["cores"]
 assert len(d["pairs"])==len(CFG["phases"])*CFG["rounds"]
 assert len(d["rows"])==3*len(d["pairs"])
 for name in ("runtime.py","core_binding.py","run_serving.py","decode_route.py","plugin/sitecustomize.py"):
  assert sha(HERE/name)==d["source_sha256"][name],name
 ids=read(p.parent/"input_ids.json")
 if inputs is None:inputs=ids
 assert ids==inputs
 for phase in CFG["phases"]:
  assert d["input_sha256"][phase]==hashlib.sha256(json.dumps(ids[phase],separators=(",",":")).encode()).hexdigest()
 lc=collections.defaultdict(list);mc=collections.defaultdict(list)
 for file,target in (("layer_trace.jsonl",lc),("model_trace.jsonl",mc)):
  for line in (p.parent/file).read_text().splitlines():
   if line.strip():
    r=json.loads(line);target[r["control"]["arm"]].append(r)
 raw={r["arm"]:r for r in d["rows"]}
 for r in d["rows"]:
  phase=r["workload"];n=r["cores"];ls=lc[r["arm"]];ms=mc[r["arm"]];steps=1 if phase=="prefill" else 63
  assert r["steps"]==steps and r["output_tokens"]==(1 if phase=="prefill" else 64)
  assert [x["mode"] for x in ms]==["EXTEND"]+["DECODE"]*(0 if phase=="prefill" else 63)
  assert len(ls)==len(ms)==(1 if phase=="prefill" else 64)
  assert ls[0]["prefix_lens"]==[0] and ls[0]["tokens"]==ms[0]["tokens"]==r["input_length"]==len(ids[phase])
  assert all(x["operator_calls"]==1 for x in ls)
  for x in ms:
   w=x["workers"];assert x["batch_size"]==1 and x["kda_calls"]==20 and w["threads"]==w["physical_cores"]==n
   assert len(set(w["worker_cpus"]))==n and all(t==1 for t in w["worker_affinity_counts"])
   assert w["omp_max_threads"]==n and len(w["openmp_libraries"])==1
  pairs=list(zip(ls,ms)) if phase=="prefill" else list(zip(ls[1:],ms[1:]))
  assert len(pairs)==steps
  if phase=="decode":
   assert all(l["tokens"]==m["tokens"]==1 and l["timing_boundary"]=="complete_decode_operator" for l,m in pairs)
  expected={"kernel_ms":sum(l["operator_phase_ms"]["recurrence"] if phase=="prefill" else l["operator_wall_ms"] for l,m in pairs),
   "layer_ms":sum(l["layer_ms"] for l,m in pairs)}
  if phase=="prefill":expected["model_ms"]=sum(m["model_ms"] for l,m in pairs)
  assert all(abs(r["metrics"][k]-v)<1e-8 for k,v in expected.items())
  assert all(r["counter_delta"][k]==0 for k in ("head_growth","cw64_growth","pool_misses","decode_packs","decode_workspace"))
  nrequests+=1
  if phase=="decode":decode_steps+=steps
  else:prefill_calls+=1
 for pair in d["pairs"]:
  a,c,b=[raw[k] for k in pair["arms"]];phase=pair["workload"];n=pair["cores"]
  assert all(r["workload"]==phase and r["cores"]==n for r in (a,c,b))
  assert a["variant"]==b["variant"]==("G" if phase=="prefill" else "Base") and c["variant"]==("S3" if phase=="prefill" else "FuseRow1")
  assert a["output_ids"]==b["output_ids"]==c["output_ids"]
  for metric in c["metrics"]:
   av=a["metrics"][metric];bv=b["metrics"][metric];cv=c["metrics"][metric];steps=c["steps"]
   paired.append({"seed":d["seed"],"workload":phase,"cores":n,"metric":metric,"round":pair["round"],
    "baseline_ms":(av+bv)/2/steps,"candidate_ms":cv/steps,"speedup":(av+bv)/2/cv,"aa":abs(av-bv)/((av+bv)/2),
    "status":str(p.relative_to(DEST)),"arms":pair["arms"]})
 for phase in CFG["phases"]:
  ids_out={tuple(r["output_ids"]) for r in d["rows"] if r["workload"]==phase}
  assert len(ids_out)==1
  parity.setdefault(phase,[]).append(list(next(iter(ids_out))))
  for n in [d["cores"]]:
   metrics=("kernel_ms","layer_ms","model_ms") if phase=="prefill" else ("kernel_ms","layer_ms")
   for metric in metrics:
    rs=[r for r in paired if r["seed"]==d["seed"] and r["workload"]==phase and r["cores"]==n and r["metric"]==metric]
    assert len(rs)==CFG["rounds"]
    row={"seed":d["seed"],"baseline_ms":statistics.median(r["baseline_ms"] for r in rs),
     "candidate_ms":statistics.median(r["candidate_ms"] for r in rs),"speedup":statistics.median(r["speedup"] for r in rs),
     "aa_max":max(r["aa"] for r in rs)}
    groups[(phase,n,metric)].append(row)
    loads[(d["seed"],phase,n,metric)]=row
for phase,outputs in parity.items():
 assert len({tuple(x) for x in outputs})==1,(phase,"Cross-load/core output parity failed")
rows=[]
for (phase,n,metric),rs in sorted(groups.items()):
 assert len(rs)==3
 base_scaling=[loads[(r["seed"],phase,32,metric)]["baseline_ms"]/r["baseline_ms"] for r in rs]
 cand_scaling=[loads[(r["seed"],phase,32,metric)]["candidate_ms"]/r["candidate_ms"] for r in rs]
 rows.append({"workload":phase,"cores":n,"metric":metric,
  "baseline_ms":statistics.median(r["baseline_ms"] for r in rs),"candidate_ms":statistics.median(r["candidate_ms"] for r in rs),
  "speedup":gm([r["speedup"] for r in rs]),"process_min":min(r["speedup"] for r in rs),"process_max":max(r["speedup"] for r in rs),
  "aa_max":max(r["aa_max"] for r in rs),"aa_pass":max(r["aa_max"] for r in rs)<=CFG["aa_gate"],
  "baseline_vs32":gm(base_scaling),"candidate_vs32":gm(cand_scaling),
  "candidate_vs32_min":min(cand_scaling),"candidate_vs32_max":max(cand_scaling),"per_load":rs})
# Verify selected workload IDs equal the previous 64-core campaign.
if "prefill" in CFG["phases"]:
 old=next((ROOT/"reports/kda_system/prefill_paper_20261203/serving").glob("main_0_*/input_ids.json"))
 assert inputs["prefill"]==read(old)[str(CFG["prefill_length"])]
if "decode" in CFG["phases"]:
 assert inputs["decode"]==read(ROOT/"reports/kda_system/decode_paper_20261203/input_ids.json")
assert nrequests==3*len(CFG["cores"])*len(CFG["phases"])*CFG["rounds"]*3
result={"complete":True,"config":CFG,"rows":rows,"paired":paired,"main_requests":nrequests,
 "main_pairs":nrequests//3,
 "prefill_forwards":prefill_calls,"decode_forwards":decode_steps,
 "aa_failed_cells":sum(not r["aa_pass"] for r in rows),"output_ids":parity,"native_manifest":manifest}
(DEST/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
fields=[k for k in rows[0] if k!="per_load"]
with (DEST/"core_scaling.csv").open("w") as f:
 w=csv.DictWriter(f,fields);w.writeheader();w.writerows({k:r[k] for k in fields} for r in rows)
(DEST/"paired.json").write_text(json.dumps(paired,indent=2)+"\n")
check={"complete":True,"loads":len(main),"loads_per_core":3,"main_requests":nrequests,"main_pairs":result["main_pairs"],
 "main_prefill_forwards":prefill_calls,"main_decode_forwards":decode_steps,"numerical_records":numeric["count"],
 "actual_worker_binding_verified":True,"worker_mapping_checked_once_per_load":True,
 "per_forward_torch_thread_count_asserted":True,"places_team_recreation_verified":True,
 "input_ids_match_previous_64core_cases":True,"output_parity":True,
 "zero_main_workspace_growth":True,"workspace_scope":"Persistent growth/miss/pack counters inside main measured forwards; decode EXTEND excluded; not all malloc calls.",
 "aa_failed_cells":result["aa_failed_cells"],"performance_aa_all_cells_pass":result["aa_failed_cells"]==0,
 "source_sha256":{str(p.relative_to(HERE)):sha(p) for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts},
 "scope":"Provenance/geometry/numerical checks passed. Failed A/A cells remain diagnostic; no CPU isolation."}
for p in HERE.rglob("*.py"):
 if "__pycache__" not in p.parts:ast.parse(p.read_text(),filename=str(p))
(DEST/"publication_check.json").write_text(json.dumps(check,indent=2)+"\n")
print("CORE_SCALING_CHECK_COMPLETE",nrequests,result["aa_failed_cells"],flush=True)
