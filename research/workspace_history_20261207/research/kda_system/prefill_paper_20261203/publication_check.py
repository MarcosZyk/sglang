"""Verify the complete paper matrix and provenance before publishing. Docker only."""
from pathlib import Path
import ast,hashlib,json,subprocess
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
DEST=ROOT/"reports/kda_system/prefill_paper_20261203"
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  while chunk:=f.read(16<<20):h.update(chunk)
 return h.hexdigest()
cfg=read(HERE/"config.json");summary=read(DEST/"summary.json");validation=read(DEST/"capture_validation.json")
assert summary["complete"] and validation["complete"] and validation["count"]==48
receipt=read(HERE/"generated/receipt.json")
assert sha(HERE/"generated/graph.cpp")==receipt["generated_sha256"]
assert sha(ROOT/".cache/torch_extensions/kda_paper_prefill_20261203/kda_paper_prefill_20261203.so")==receipt["binary_sha256"]
for name,rel in {
 "three_step":".cache/torch_extensions/kda_three_step_20261202/kda_three_step_20261202.so",
 "head_reuse":".cache/torch_extensions/kda_head_reuse_20261202/kda_head_reuse_20261202.so",
 "cw64":".cache/torch_extensions/kda_state_io_cw_20261202/kda_state_io_cw_20261202.so",
 "gpu_v7":".cache/torch_extensions/kda_gpu_port_v7_20261201/kda_gpu_port_v7.so",
}.items():assert sha(ROOT/rel)==receipt["dependency_binaries"][name]

frozen=read(HERE/"frozen_runtime_inputs/manifest.json")
for row in frozen["files"]:
 assert sha(HERE/row["snapshot_path"])==row["sha256"]
 assert sha(ROOT/row["restore_path"])==row["sha256"]
for rel,digest in frozen["native_binaries"].items():assert sha(ROOT/rel)==digest
all_statuses=[(p,read(p)) for p in sorted((DEST/"serving").glob("main_*/status.json"))]
statuses=[(p,d) for p,d in all_statuses if d["complete"]]
failed=[(p,d) for p,d in all_statuses if not d["complete"]]
assert all(d.get("error") and not d["rows"] and not d["warmups"] for p,d in failed)

assert len(statuses)==3 and sorted(d["seed"] for _,d in statuses)==cfg["model_load_seeds"]
topology={}
for line in subprocess.check_output(["lscpu","-p=CPU,CORE,SOCKET"],text=True).splitlines():
 if line and not line.startswith("#"):
  cpu,core,socket=map(int,line.split(","));topology[cpu]=(socket,core)
reference=statuses[0][1]
requests=0;triplets=0
measured=("run_serving.py","paper_runtime.py","plugin/sitecustomize.py")
for p,d in statuses:
 assert d["complete"] and not d["pilot"] and d["config"]==cfg and d["graph_receipt"]==receipt
 assert d["config_sha256"]==sha(HERE/"config.json")
 for rel in measured:assert d["source_sha256"][rel]==sha(HERE/rel),rel
 assert len(d["rows"])==324 and len(d["pairs"])==108
 assert d["model_revision"]==reference["model_revision"] and d["image_digest"]==reference["image_digest"]
 assert d["input_ids_sha256"]==reference["input_ids_sha256"]
 input_ids=read(p.parent/"input_ids.json")
 for length,digest in d["input_ids_sha256"].items():
  assert len(input_ids[length])==int(length)
  assert hashlib.sha256(json.dumps(input_ids[length],separators=(",",":")).encode()).hexdigest()==digest

 lr=[json.loads(x) for x in (p.parent/"layer_trace.jsonl").read_text().splitlines() if x.strip()]
 mr=[json.loads(x) for x in (p.parent/"model_trace.jsonl").read_text().splitlines() if x.strip()]
 for row in d["rows"]:
  L=row["length"];arm=row["arm"]
  l=[r for r in lr if r["arm"]==arm and r["phase"]=="main"]
  m=[r for r in mr if r["control"]["arm"]==arm and r["control"]["phase"]=="main"]
  assert len(l)==len(m)==1
  l,m=l[0],m[0]
  assert l["tokens"]==m["tokens"]==L and l["mode"]==m["mode"]=="EXTEND"
  assert l["batch_size"]==m["batch_size"]==1 and l["prefix_lens"]==[0]
  assert l["operator_calls"]==1 and m["kda_calls"]==20
  assert len(set(m["workers"]["worker_cpus"]))==cfg["cores"] and all(n==1 for n in m["workers"]["worker_affinity_counts"])
  assert len({topology[cpu] for cpu in m["workers"]["worker_cpus"]})==cfg["cores"]
  assert sorted(m["workers"]["worker_cpus"])==sorted(reference["launch_workers"]["worker_cpus"])

  assert row["coverage"]["decode_calls"]==0 and len(row["output_ids"])==1
  assert all(row["counter_delta"][k]==0 for k in ("head_growth","cw64_growth","pool_misses"))
  assert abs(l["operator_phase_ms"]["recurrence"]-row["metrics"]["prefill_kernel_ms"])<1e-9
  assert abs(m["model_ms"]-row["metrics"]["model_prefill_ms"])<1e-9
  requests+=1
 triplets+=len(d["pairs"])
assert requests==972 and triplets==324
for L,digest in validation["capture_sha256"].items():
 assert sha(DEST/"captures"/f"L{L}.pt")==digest
for p in HERE.glob("*.py"):ast.parse(p.read_text(),filename=str(p))
figures=list((DEST/"figures").glob("*"));assert len(figures)==9
result={"complete":True,"config":cfg,"main_requests":requests,"paired_triplets":triplets,"independent_model_loads":3,
 "capture_validation_records":validation["count"],"native_receipt":receipt,
 "frozen_runtime_text_files":len(frozen["files"]),"native_binary_hashes":frozen["native_binaries"],
 "measured_source_sha256":{rel:sha(HERE/rel) for rel in measured},
 "config_sha256":sha(HERE/"config.json"),"model_revision":statuses[0][1]["model_revision"],
 "image_digest":statuses[0][1]["image_digest"],"figures":[p.name for p in figures],
 "worker_cpus":reference["launch_workers"]["worker_cpus"],"distinct_physical_cores":cfg["cores"],
 "input_ids_sha256":reference["input_ids_sha256"],
 "source_sha256":{p.name:sha(p) for p in HERE.glob("*.py")},
 "main_aa_failed_cells":sum(not r["aa_pass"] for r in summary["rows"] if r["baseline"]=="G" and r["candidate"]=="S3"),
 "failed_startup_attempts":[{"status":str(p.relative_to(DEST)),"error":d["error"],"main_rows":len(d["rows"])} for p,d in failed],
 "note":"Geometries, provenance and raw clocks checked. A/A failure flags remain; no discarded samples. Failed zero-sample startup attempts are retained separately."}
(DEST/"publication_check.json").write_text(json.dumps(result,indent=2)+"\n")
inventory=[{"path":str(p.relative_to(DEST)),"bytes":p.stat().st_size,"sha256":sha(p)}
           for p in sorted(DEST.rglob("*")) if p.is_file() and "captures" not in p.parts and p.name!="evidence_manifest.json"]
(DEST/"evidence_manifest.json").write_text(json.dumps(inventory,indent=2)+"\n")
print("PAPER_PUBLICATION_CHECK_COMPLETE",requests,triplets,result["main_aa_failed_cells"],flush=True)
