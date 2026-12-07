"""Archive all diagnosis rows and numerical evidence; never labels them publishable."""
from pathlib import Path
import gzip,hashlib,json,shutil
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent;ROOT=Path("/workspace/reports/kda_system/paper_clean_20261207")
OUT=HERE/"evidence";OUT.mkdir(parents=True,exist_ok=True)
manifest=[]
def copy(source,target):
 target.parent.mkdir(parents=True,exist_ok=True)
 raw=source.read_bytes()
 if source.suffix in (".jsonl",".log"):
  target=target.with_suffix(target.suffix+".gz")
  with target.open("wb") as f:
   with gzip.GzipFile(fileobj=f,mode="wb",mtime=0) as z:z.write(raw)
 else:target.write_bytes(raw)
 manifest.append({"source":str(source),"artifact":str(target.relative_to(OUT)),
  "raw_bytes":len(raw),"raw_sha256":hashlib.sha256(raw).hexdigest(),
  "artifact_sha256":hashlib.sha256(target.read_bytes()).hexdigest()})
for name in ("progress_acceptance.json","publication_check.json","numeric_prefill_all_lengths.json","numeric_decode_all_batches.json",
 "numeric_scaling_32.json","numeric_scaling_48.json","numeric_scaling_80.json","exp1_profile_validation.json",
 "diagnostic_l1_validation.json","diagnostic_cold_validation.json","detail_routing_storage_validation.json",
 "numeric_prefill_buffers_fixed.json","buffer_reuse_validation.json","mixed_length_functional_validation.json",
 "functional_protocol_checks.json"):
 source=ROOT/name
 if source.exists():copy(source,OUT/source.name)
for folder in sorted(ROOT.iterdir()):
 if folder.is_dir() and (folder.name.startswith("stage0_") or folder.name in ("host","exp1_inventory","decode_capture_validation","detail_functional_validation","mixed_length_functional")):
  for source in sorted(folder.rglob("*")):
   if not source.is_file() or source.suffix in (".pt",".tmp"):continue
   if "__pycache__" in source.parts:continue
   copy(source,OUT/"raw"/source.relative_to(ROOT))
receipt=json.loads((HERE/"build_receipt.json").read_text())
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
assert sha(HERE/"graph.cpp")==receipt["source_sha256"]
assert sha(HERE/"gpu_v7_audit.cpp")==receipt["gpu_audit_source_sha256"]
assert sha(receipt["binary"])==receipt["binary_sha256"]
assert sha(Path(receipt["binary"]).parent/"kda_paper_gpu_v7_audit.so")==receipt["gpu_audit_binary_sha256"]
assert sha(Path(receipt["binary"]).parent/"affinity.so")==receipt["affinity_binary_sha256"]
for rel,expected in receipt["dependencies"].items():
 assert sha(Path("/workspace/.cache/torch_extensions")/rel)==expected,(rel,expected)
copy(HERE/"build_receipt.json",OUT/"build_receipt.json")
source_manifest={str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.rglob("*"))
 if p.is_file() and "evidence" not in p.relative_to(HERE).parts and "__pycache__" not in p.parts}
(OUT/"file_manifest.json").write_text(json.dumps({"complete":True,"publication_pass":False,
 "scope":"All raw diagnosis rows and server logs preserved, JSONL/log losslessly gzipped. The .log.gz artifact names bypass the repository's *.log ignore rule. Activation .pt captures stay on AMX server; replay SHA256 is recorded in numerical evidence. No official speedup matrix is claimed.",
 "source_sha256":source_manifest,"artifacts":manifest},indent=2)+"\n")
print("PROGRESS_PACKAGED",len(manifest),flush=True)
