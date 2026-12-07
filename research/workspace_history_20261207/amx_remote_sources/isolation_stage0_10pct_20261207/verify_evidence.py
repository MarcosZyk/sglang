"""Verify lossless evidence archives independently of the archive writer."""
from pathlib import Path
import gzip,hashlib,json
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent
sha=lambda data:hashlib.sha256(data).hexdigest()
run=HERE/"evidence/stage0_v4";diag=HERE/"evidence/diagnostics"
counts={};archives=0;bytes_total=0
for folder,name in ((run,"file_manifest.json"),(diag,"manifest.json")):
 manifest=json.loads((folder/name).read_text())
 for r in manifest["artifacts"]:
  path=folder/r["artifact"];compressed=path.read_bytes()
  assert sha(compressed)==r["artifact_sha256"],path
  raw=gzip.decompress(compressed) if path.suffix==".gz" else compressed
  assert sha(raw)==r["raw_sha256"] and len(raw)==r["raw_bytes"],path
  archives+=1;bytes_total+=len(raw)
  if folder==run and path.name=="raw_samples.jsonl.gz":
   rows=[json.loads(s) for s in raw.splitlines()]
   counts[path.parent.name]={"main":sum(r["phase"]=="main" for r in rows),"warm":sum(r["phase"]=="warmup" for r in rows)}
 if name=="file_manifest.json":
  for source,expected in manifest["source_sha256"].items():assert sha((HERE/source).read_bytes())==expected,source
data=json.loads((run/"publication_check.json").read_text())
assert data["publication_accepted"] and data["complete_three_loads"] and not data["full_paper_matrix_complete"]
assert data["main_requests"]==675 and data["audited_forward_windows"]==29025
assert counts=={f"load{i}":{"main":225,"warm":12} for i in range(3)},counts
assert all(r["original_stage0_gate"] and r["passed_pairs_5pct"]==15 for r in data["required"])
for name in ("publication_check.json","summary.csv","host_summary.json"):
 archived=run/"raw"/name;compressed=archived.with_suffix(archived.suffix+".gz")
 original=gzip.decompress(compressed.read_bytes()) if compressed.exists() else archived.read_bytes()
 assert (run/name).read_bytes()==original
receipt={"complete":True,"archives_verified":archives,"uncompressed_bytes_verified":bytes_total,
 "counts":counts,"main_requests":675,"forward_windows":29025,"publication_accepted_stage0":True,
 "original_5pct_2pct_gate_pass":True,"source_sha256":sha(Path(__file__).read_bytes())}
(run/"integrity_check.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("EVIDENCE_INTEGRITY_PASS",receipt,flush=True)
