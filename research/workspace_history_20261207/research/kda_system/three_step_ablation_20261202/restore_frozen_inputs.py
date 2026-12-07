"""Verify/restore the archived text inputs inside the validated Docker baseline."""
from pathlib import Path
import argparse,hashlib,json,shutil
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("--check-only",action="store_true");args=p.parse_args()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
manifest=json.loads((HERE/"frozen_build_inputs/manifest.json").read_text())
restored=0
for item in manifest["files"]:
 src=HERE/item["snapshot_path"];dst=ROOT/item["restore_path"]
 assert hashlib.sha256(src.read_bytes()).hexdigest()==item["sha256"],src
 assert dst.resolve().is_relative_to(ROOT),dst
 if args.check_only:continue
 if dst.exists():
  assert hashlib.sha256(dst.read_bytes()).hexdigest()==item["sha256"],("existing input differs",dst)
 else:
  dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);restored+=1
print("FROZEN_INPUTS_VERIFIED",len(manifest["files"]),"restored",restored)
