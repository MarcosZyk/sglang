"""Check archive byte integrity and all declared evidence references, Docker only."""
from pathlib import Path
import gzip,hashlib,json
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
count=0
for path in sorted((HERE/"evidence").rglob("file_manifest.json")):
 m=json.loads(path.read_text());assert m["complete"]
 for r in m["artifacts"]:
  p=path.parent/r["artifact"];encoded=p.read_bytes()
  assert sha(encoded)==r["artifact_sha256"],p
  raw=gzip.decompress(encoded) if p.suffix==".gz" else encoded
  assert len(raw)==r["raw_bytes"] and sha(raw)==r["raw_sha256"],p
  count+=1
print("PRIORITY_EVIDENCE_BYTES_VERIFIED",count,flush=True)
