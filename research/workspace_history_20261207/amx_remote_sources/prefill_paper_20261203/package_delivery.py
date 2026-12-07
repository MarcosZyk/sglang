"""Seal and package completed evidence after the observer has stopped. Docker only."""
from pathlib import Path
import hashlib, json, tarfile
assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
HERE = Path(__file__).resolve().parent
DEST = ROOT / "reports/kda_system/prefill_paper_20261203"
check = json.loads((DEST / "publication_check.json").read_text())
assert check["complete"] and check["main_requests"] == 972
def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(16 << 20):
            h.update(chunk)
    return h.hexdigest()
results = [p for p in sorted(DEST.rglob("*")) if p.is_file() and "captures" not in p.parts]
inventory = [{"path": str(p.relative_to(DEST)), "bytes": p.stat().st_size, "sha256": sha(p)}
             for p in results if p.name != "evidence_manifest.json"]
(DEST / "evidence_manifest.json").write_text(json.dumps(inventory, indent=2) + "\n")
sources = [p for p in sorted(HERE.rglob("*")) if p.is_file()
           and "__pycache__" not in p.parts and "evidence" not in p.relative_to(HERE).parts
           and p.suffix not in (".so", ".o", ".pyc", ".pt")]
out = ROOT / ".cache/experiment_build/prefill_paper_20261203"
out.mkdir(parents=True, exist_ok=True)
archive = out / "prefill_paper_delivery.tar.gz"
base = Path("research/kda_system/prefill_paper_20261203")
with tarfile.open(archive, "w:gz") as tar:
    for p in sources:
        tar.add(p, arcname=str(base / p.relative_to(HERE)), recursive=False)
    for p in results:
        tar.add(p, arcname=str(base / "evidence" / p.relative_to(DEST)), recursive=False)
receipt = {"complete": True, "archive": str(archive), "bytes": archive.stat().st_size,
           "sha256": sha(archive), "source_files": len(sources), "evidence_files": len(results),
           "main_requests": check["main_requests"], "paired_triplets": check["paired_triplets"],
           "excluded": "Captured tensor files and compiled libraries remain on AMX server; hashes are preserved."}
(out / "delivery_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("PAPER_DELIVERY_SEALED", json.dumps(receipt), flush=True)
