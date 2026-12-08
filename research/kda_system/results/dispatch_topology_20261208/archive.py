"""Archive dispatch evidence and export compact auditable controls. Docker only."""
from pathlib import Path
import argparse,csv,hashlib,json,shutil,statistics,tarfile
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("--code-commit",required=True);args=p.parse_args()
pkg=Path(__file__).resolve().parents[2];dest=Path(__file__).resolve().parent
runs=pkg/"runs/dispatch_topology_20261208";dest.mkdir(parents=True,exist_ok=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(name,v):(dest/name).write_text(json.dumps(v,indent=2)+"\n")
index=[]
for run in sorted(p for p in runs.iterdir() if p.is_dir()):
 out=dest/"evidence"/run.name;out.mkdir(parents=True,exist_ok=True)
 keep=[p for p in run.iterdir() if p.is_file() and (p.suffix==".csv" or p.name in
  ("status.json","thread_inventory.json","idle_thread_cpu.json","ompt_thread_ids.json","loaded_openmp_maps.txt","empty_controls.jsonl","projection_comparison_b8.json") or p.name.startswith("teams_b"))]
 # Full setup inventories stay in the raw archive; avoid redundant host-thread lists in Git.
 copied_ready=out/"ready.json"
 if copied_ready.exists():
  assert sha(copied_ready)==sha(run/"isolation/ready.json")
  copied_ready.unlink()
 keep += [p for p in (run/"isolation").glob("*.json") if p.name in ("restored.json","session_error.json")]
 for src in keep:shutil.copy2(src,out/src.name)
 restored=read(run/"isolation/restored.json")
 assert restored["complete"] and not restored["errors"] and not restored["affinity_mismatches"]
 status=read(run/"status.json") if (run/"status.json").exists() else {}
 index.append({"run":run.name,"complete":status.get("complete",False),"restoration_complete":True,
  "latency_valid":bool(status.get("complete")) and run.name!="validate_p80",
  "scope":"Captured-input diagnostic, not paper serving latency",
  "files":[{"path":str(p.relative_to(dest)),"bytes":p.stat().st_size,"sha256":sha(p)} for p in sorted(out.iterdir())]})
archive=dest/"raw_dispatch.tar.gz"
with tarfile.open(archive,"w:gz",compresslevel=6) as tar:
 tar.add(runs,arcname="dispatch_topology_20261208")
 failed=pkg/"runs/decode_cold_topology_20261208/p48"
 assert (failed/"load0/raw_samples.jsonl").stat().st_size==0
 tar.add(failed,arcname="failed_paper_p48_startup")
 for name in ("native","runtime","bench"):
  tar.add(pkg/name,arcname="source_final/"+name,filter=lambda i:None if "__pycache__" in i.name else i)
 for src in dest.glob("*.json"):
  if src.name not in ("evidence_index.json","raw_manifest.json","mechanism_summary.json"):tar.add(src,arcname="configs/"+src.name)
write("evidence_index.json",{"runs":index,"all_raw_samples_preserved":True,"code_commit":args.code_commit,
 "historical_source":"Earlier config/source hashes are preserved in status and Git history on the research branch."})
write("raw_manifest.json",{"archives":[{"path":archive.name,"bytes":archive.stat().st_size,"sha256":sha(archive),
 "amx_absolute_path":"/home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research/research/kda_system/results/dispatch_topology_20261208/"+archive.name}],
 "includes":["All diagnostic raw data, status, isolation and restoration","Failed paper P48 startup with zero samples","Final canonical source","Numerical validation and configurations"],
 "code_commit":args.code_commit,"local_git_policy":"Compact evidence is committed. Raw archive stays on AMX; no huge binary is added to Git."})
teams=[]
for name in ("p48_team_trace","p48_fixed_projection","fixed_p32","fixed_p64","fixed_p80"):
 d=runs/name
 records=read(d/"teams_b8.json")
 for label in sorted({r["label"] for r in records}):
  regs=[reg for r in records if r["label"]==label for reg in r["regions"]]
  teams.append({"run":name,"label":label,"regions":len(regs),"requested":sorted({r["requested"] for r in regs}),
   "actual":sorted({r["actual"] for r in regs}),"median_region_us":statistics.median(r["region_us"] for r in regs),
   "min_region_us":min(r["region_us"] for r in regs),"max_region_us":max(r["region_us"] for r in regs)})
projection=[]
for name in ("p48_fixed_projection","fixed_p80"):
 values=read(runs/name/"projection_comparison_b8.json")
 for variant in ("Base","FuseRow1"):
  selected=[r for r in values if r["variant"]==variant]
  a={r["sample"]:r for r in selected if r["projection"]=="onednn"}
  c={r["sample"]:r for r in selected if r["projection"]=="fixed"};assert a.keys()==c.keys()
  projection.append({"run":name,"variant":variant,"pairs":len(a),
   "onednn_total_median_us":statistics.median(v["projection_plus_cpp_us"] for v in a.values()),
   "fixed_total_median_us":statistics.median(v["projection_plus_cpp_us"] for v in c.values()),
   "paired_saved_median_us":statistics.median(a[k]["projection_plus_cpp_us"]-c[k]["projection_plus_cpp_us"] for k in a),
   "paired_speedup_median":statistics.median(a[k]["projection_plus_cpp_us"]/c[k]["projection_plus_cpp_us"] for k in a)})
write("mechanism_summary.json",{"teams":teams,"projection_controls":projection,
 "scope":"Diagnostic OMPT/captured input, not paper latency. Common repair applies to both designs.",
 "excluded_latency_runs":["validate_p80"],"paper_failed_startup_has_zero_samples":True})
print(json.dumps({"archive_bytes":archive.stat().st_size,"diagnostics":len(index),"compact_evidence_bytes":sum(p.stat().st_size for p in (dest/"evidence").rglob("*") if p.is_file()),"complete":True}))
