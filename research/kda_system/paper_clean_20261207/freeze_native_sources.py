"""Freeze the sources actually used by all cached native dependencies."""
from pathlib import Path
import hashlib,json,re,shutil
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent;OUT=HERE/"frozen_native"
receipt=json.loads((HERE/"build_receipt.json").read_text())
rels=set(receipt["dependencies"])
rels.update(("kda_short_conv_20261127/kda_short_conv_20261127.so",
 "kda_short_conv_fused_v2_20261128/kda_short_conv_fused_v2_20261128.so",
 "kda_cache_vecnorm_20261201/kda_cache_vecnorm.so",
 "kda_graph_ab_v2_20261201/kda_graph_ab_v2_20261201.so",
 "kda_gpu_port_v7_detail_20261130/kda_gpu_port_v7_detail.so"))
sources={};binaries={};metadata={};unresolved=[]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def preserve(source,kind):
 source=source.resolve();relative=source.relative_to(ROOT)
 target=OUT/kind/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
 return str(target.relative_to(OUT))
def source_file(source):
 source=source.resolve();key=str(source.relative_to(ROOT))
 if key in sources:return
 sources[key]={"sha256":sha(source),"frozen":preserve(source,"workspace")}
 for include in re.findall(r'#include\s+"([^"]+)"',source.read_text()):
  candidates=[Path(include)] if include.startswith("/") else [source.parent/include,ROOT/include]
  found=next((p for p in candidates if p.is_file()),None)
  if found is not None and found.resolve().is_relative_to(ROOT):source_file(found)
  elif include.endswith((".inc",".cpp",".cc",".cxx")):unresolved.append({"source":key,"include":include})
for rel in sorted(rels):
 binary=ROOT/".cache/torch_extensions"/rel
 binaries[rel]=sha(binary)
 ninja=binary.parent/"build.ninja";assert ninja.is_file(),("missing native build recipe",binary)
 metadata[rel]={"ninja_sha256":sha(ninja),"frozen_ninja":preserve(ninja,"build_metadata")}
 legacy_receipt=binary.parent/"receipt.json"
 if legacy_receipt.exists():metadata[rel]["legacy_receipt"]=preserve(legacy_receipt,"build_metadata")
 paths=re.findall(r"/workspace/[^\s:]+\.(?:cpp|cc|cxx)",ninja.read_text())
 assert paths,("no project compile source",ninja)
 for path in set(paths):source_file(Path(path))
assert not unresolved,unresolved
source_file(ROOT/".cache/affinity_probe/probe.cpp")
binaries["affinity_probe/probe.so"]=sha(ROOT/".cache/affinity_probe/probe.so")
(OUT/"manifest.json").write_text(json.dumps({"complete":True,"binaries_sha256":binaries,
 "sources":sources,"build_metadata":metadata,"scope":"Project sources and quoted local includes read from the exact cached build.ninja files. System/Torch headers are supplied by the frozen Docker image. No existing source or binary was modified."},indent=2)+"\n")
print("FROZEN_NATIVE_SOURCES",len(binaries),len(sources),flush=True)
