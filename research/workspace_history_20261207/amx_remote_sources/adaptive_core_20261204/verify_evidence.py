"""Check provenance, numerical records, binding, work counts and frozen native binaries."""
from pathlib import Path
import ast,json
assert Path("/.dockerenv").exists()
from common import ROOT,HERE,sha
DEST=ROOT/"reports/kda_system/adaptive_core_20261204"
read=lambda p:json.loads(p.read_text())
summary=read(DEST/"summary.json");assert summary["complete"]
config=read(HERE/"config.json");selection=read(DEST/"final_selection.json")
capture=ROOT/"reports/kda_system/core_scaling_20261204/captures/L16384.pt"
capture_sha=sha(capture)
patterns={"screen":"screen_c*_seed*.json","team_screen":"team_screen_c*_seed*.json","confirm":"final_confirm_c*_seed*.json","graph":"graph_c*_seed*.json"}
scripts={"screen":HERE/"source_history/screen_v1_benchmark.py","team_screen":HERE/"benchmark_team.py","confirm":HERE/"benchmark_final.py","graph":HERE/"graph_benchmark.py"}
totals={}
for label,pattern in patterns.items():
 records=[read(p) for p in sorted(DEST.glob(pattern))]
 assert len(records)==12 and {r["cores"] for r in records}=={32,48,64,80}
 expected_seeds={30,31,32} if label=="graph" else ({20,21,22} if label=="confirm" else {10,11,12})
 assert {(r["cores"],r["seed"]) for r in records}=={(n,s) for n in (32,48,64,80) for s in expected_seeds}
 for r in records:
  assert r["complete"] and r["capture_sha256"]==capture_sha and r["script_sha256"]==sha(scripts[label])
  assert r["zero_warm_scratch_growth"] and r["zero_pool_misses"]
  w=r["workers"];n=r["cores"]
  assert w["threads"]==w["physical_cores"]==w["omp_max_threads"]==n
  assert len(set(w["worker_cpus"]))==n and all(c==1 for c in w["worker_affinity_counts"]) and len(w["openmp_libraries"])==1
  if label in ("confirm","graph"):assert r["selection_sha256"]==sha(DEST/"final_selection.json")
  for pair in r["pairs"]:
   assert abs(pair["baseline_ms"]-(pair["before"]["median_ms"]+pair["after"]["median_ms"])/2)<1e-9
   assert abs(pair["speedup"]-pair["baseline_ms"]/pair["candidate"]["median_ms"])<1e-9
  if label!="graph":
   for profile in r["profiles"]:
    name=profile["variant"]
    expected=64 if n==80 and name=="frozen" else (32 if name=="uniform1" else n)
    assert profile["workers_with_consume"]==expected
    if name in ("uniform1","queue32","team_shared"):assert profile["prepare_chunks"]==16384
    if name=="team_shared":assert profile["consume_chunks"]==512*n
    if name=="queue32":assert profile["consume_chunks"]==65536
    if name=="frozen":assert profile["consume_chunks"]==32768 and profile["prepare_chunks"]==32768
 totals[label]={"processes":len(records),"pairs":sum(len(r["pairs"]) for r in records),
  "aa_passing_pairs":sum(p["aa_relative"]<=.05 for r in records for p in r["pairs"])}
for prefix,script in (("validation","validate.py"),("team_validation","validate_team.py")):
 v=read(DEST/f"{prefix}.json");assert v["complete"] and len(v["cores"])==4
 for r in v["cores"]:
  assert r["source_sha256"]==sha(HERE/script) and r["capture_sha256"]==capture_sha
  assert r["zero_warm_scratch_growth"] and r["duplicate_slot_rejected"]
  assert all(e["bitwise"] and e["finite"] and e["nrms"]==0 for c in r["records"] for e in c["errors"])
 for n in (32,48,64,80):assert read(DEST/f"{prefix}_c{n}.json")["complete"]
original=ROOT/"research/kda_system/core_scaling_20261204"
manifest=read(original/"frozen_inputs/manifest.json")
for rel,digest in manifest.items():
 if rel.endswith(".so"):assert sha(ROOT/rel)==digest,rel
for name in ("kda_adaptive_20261204","kda_budget_team_20261204","kda_budget_graph_20261204"):
 build=ROOT/".cache/torch_extensions"/name;receipt=read(build/"receipt.json")
 assert receipt["complete"] and sha(build/(name+".so"))==receipt["binary_sha256"]
helper=ROOT/".cache/experiment_build/core_worker_audit_20261204"
assert sha(helper/"kda_worker_inputs_20261204.so")==read(helper/"receipt.json")["binaries"]["kda_worker_inputs_20261204.so"]
for file in HERE.rglob("*.py"):
 if "__pycache__" not in file.parts:ast.parse(file.read_text(),filename=str(file))
checks={"complete":True,"basis_commit":"28aab5b196","totals":totals,
 "all_numerical_bitwise":True,"all_measured_warm_scratch_growth_zero":True,"all_measured_pool_misses_zero":True,
 "actual_workers_and_physical_binding_verified":True,"worker_consumption_counts_verified":True,
 "frozen_native_binaries_unchanged":True,"source_hashes_verified":True,
 "core_aa_failed_cells":sum(not r["aa_pass"] for r in summary["confirm"]),
 "graph_aa_failed_cells":sum(not r["aa_pass"] for r in summary["graph"]),
 "publication_ready_performance":all(r["aa_pass"] for r in summary["confirm"]+summary["graph"]),
 "limits":"AA failures retained, no exclusive CPU isolation; work counts are not AMX peak utilization; core and graph replay are not layer/model serving.",
 "capture_sha256":capture_sha}
(DEST/"verification.json").write_text(json.dumps(checks,indent=2)+"\n")
files={str(p.relative_to(DEST)):sha(p) for p in DEST.rglob("*") if p.is_file() and p.name!="evidence_manifest.json"}
sources={str(p.relative_to(HERE)):sha(p) for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts and "evidence" not in p.parts}
(DEST/"evidence_manifest.json").write_text(json.dumps({"complete":True,"files":files,"sources":sources},indent=2)+"\n")
print("ADAPTIVE_VERIFIED",json.dumps(checks),flush=True)
