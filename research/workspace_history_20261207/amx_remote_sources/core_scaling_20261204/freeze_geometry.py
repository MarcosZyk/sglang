"""Freeze the existing scheduling source and validate its native build receipt."""
from pathlib import Path
import hashlib,json
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
receipt=ROOT/".cache/torch_extensions/kda_head_reuse_20261202/receipt.json"
r=json.loads(receipt.read_text())
inc=ROOT/"research/kda_system/intra_head_allocation_fix_20261202/cooperative_head_reuse.inc"
cpp=ROOT/".cache/torch_extensions/kda_head_reuse_20261202/kda_head_reuse_20261202.cpp"
binary=cpp.with_suffix(".so")
assert sha(inc)==r["fixed_candidate_sha256"]
assert sha(cpp)==r["generated_sha256"]
assert sha(binary)==r["binary_sha256"]
out=HERE/"frozen_geometry";out.mkdir(exist_ok=True)
files=[inc,cpp,receipt];manifest={}
for p in files:
 (out/p.name).write_bytes(p.read_bytes())
 manifest[str(p.relative_to(ROOT))]=sha(p)
(out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
print("CORE_GEOMETRY_FROZEN",flush=True)
