"""Save immutable build inputs and serving fixtures. Run in Docker."""
from pathlib import Path
import hashlib,json,shutil
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
OUT=HERE/"frozen_build_inputs"
NAMES=("kda_head_reuse_20261202","kda_head_diagnostic_20261201",
 "kda_graph_head_diag_20261201","kda_graph_head_reuse_20261202",
 "kda_state_io_cw_20261202","kda_cache_vecnorm_20261201",
 "kda_gpu_port_v7_20261201","kda_graph_ab_v2_20261201",
 "kda_short_conv_20261127","kda_short_conv_fused_v2_20261128",
 "kda_cache_team_only_e2e_20261201","kda_graph_coop_e2e_20261201")
files=[]
for name in NAMES:
 src=ROOT/".cache/torch_extensions"/name
 assert src.is_dir(),src
 for p in sorted(src.iterdir()):
  if p.suffix not in (".cpp",".inc",".h",".hpp",".json") and p.name!="build.ninja":continue
  if not p.is_file():continue
  rel=p.relative_to(ROOT);dst=OUT/rel
  dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
  files.append({"restore_path":str(rel),"snapshot_path":str(dst.relative_to(HERE)),
   "sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"bytes":p.stat().st_size})
fixture=ROOT/"reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4"
for name in ("plan.json","payload.json"):
 p=fixture/name;dst=OUT/p.relative_to(ROOT)
 dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
 files.append({"restore_path":str(p.relative_to(ROOT)),"snapshot_path":str(dst.relative_to(HERE)),
  "sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"bytes":p.stat().st_size})
(OUT/"manifest.json").write_text(json.dumps({"files":files,
 "scope":"Text source/build receipts and request fixtures; rebuild compiled libraries inside the validated Docker baseline",
 "image_digest":"sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503"},indent=2)+"\n")
print("FROZEN_INPUTS_SAVED",len(files),sum(f["bytes"] for f in files))
