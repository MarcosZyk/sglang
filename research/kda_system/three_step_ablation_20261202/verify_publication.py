"""Verify the Git publication payload inside Docker without rerunning timings."""
from pathlib import Path
import argparse,hashlib,json,re
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);args=p.parse_args()
ROOT=args.root.resolve();K=ROOT/"research/kda_system";S=K/"three_step_ablation_20261202"
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
frozen=json.loads((S/"frozen_build_inputs/manifest.json").read_text())
for item in frozen["files"]:
 assert sha(S/item["snapshot_path"])==item["sha256"],item["snapshot_path"]
summary=json.loads((S/"evidence/summary.json").read_text())
assert summary["complete"] and summary["main_requests"]==108
assert summary["main_cross_algorithm_output_ids_identical"]
assert summary["steady_scratch_growths"]==[0,0]
assert sha(S/"analyze.py")==summary["analyzer_sha256"]
assert sha(K/"cooperative_head_20261130/cooperative_head.inc")=="82b3c21d188f8098de206be3858afee83c4a69e5d5a1126c8720940a45c10372"
statuses=[json.loads(x.read_text()) for x in (S/"evidence/serving").glob("*/status.json")]
assert len(statuses)==3 and {s["seed"] for s in statuses}=={0,1,2}
for s in statuses:
 assert s["complete"] and s["output_parity"] and len(s["rows"])==36
 for rel,digest in s["source_sha256"].items():assert sha(ROOT/rel)==digest,rel
 for row in s["rows"]:
  assert len(row["output_ids"])==32
  assert abs(row["total_ms"]-row["ttft_ms"]-row["decode_ms"])<1e-6
assert len((S/"evidence/seven_metrics.csv").read_text().splitlines())==29
roots=[K/name for name in ("intra_head_diagnosis_20261201","intra_head_allocation_fix_20261202",
 "consumption_size_study_20261202","state_io_cw_study_20261202","pipeline_origin_audit_20261202","three_step_ablation_20261202")]
patterns=[re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
 re.compile(rb"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
 re.compile(rb"\bgithub_pat_[A-Za-z0-9_]{30,}\b"),
 re.compile(rb"\bAKIA[A-Z0-9]{16}\b")]
findings=[];file_count=0;total_bytes=0;python_count=0
for directory in roots:
 for path in directory.rglob("*"):
  if not path.is_file():continue
  assert path.suffix not in (".so",".o",".pyc"),path
  data=path.read_bytes();file_count+=1;total_bytes+=len(data)
  if any(pattern.search(data) for pattern in patterns):findings.append(str(path.relative_to(ROOT)))
  if path.suffix==".py":
   compile(data,str(path),"exec");python_count+=1
  if path.suffix==".json":
   obj=json.loads(data)
   if isinstance(obj,list):
    for item in obj:
     if not isinstance(item,dict):continue
     for value in item.get("Config",{}).get("Env",[]):
      key,_,v=value.partition("=")
      if v and re.search(r"(?:^|_)(?:TOKEN|PASSWORD|SECRET|API_KEY)$",key):
       findings.append(str(path.relative_to(ROOT))+":env:"+key)
assert not findings,findings
# Check links within each newly published study, including evidence subdirectories.
missing=[];archived_context_links=[]
for directory in roots:
 for path in directory.rglob("*.md"):
  for link in re.findall(r"\]\(([^)]+)\)",path.read_text()):
   target=link.split("#",1)[0].strip("<>")
   if not target or re.match(r"(?:https?://|/|mailto:|app:)",target):continue
   resolved=(path.parent/target).resolve()
   if resolved.is_relative_to(directory.resolve()) and not resolved.exists():
    entry=str(path.relative_to(ROOT))+":"+target
    if path.is_relative_to(K/"pipeline_origin_audit_20261202/evidence"):
     archived_context_links.append(entry)
    else:
     missing.append(entry)
result={"complete":not missing,"main_requests":108,"loads":3,"main_output_ids_identical":True,
 "frozen_inputs_verified":len(frozen["files"]),"files":file_count,"bytes":total_bytes,
 "python_files_parsed":python_count,"credential_findings":findings,"missing_study_links":missing,
 "raw_snapshot_links_requiring_original_directory_context":archived_context_links}
(ROOT/"PUBLICATION_VALIDATION.json").write_text(json.dumps(result,indent=2)+"\n")
print("PUBLICATION_VERIFY",json.dumps(result),flush=True)
assert not missing,missing
