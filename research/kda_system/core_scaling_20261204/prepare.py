"""Compile affinity helper; freeze the actual dependencies. Docker only."""
from pathlib import Path
import ast,hashlib,json,subprocess,torch
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
build=ROOT/".cache/experiment_build/core_scaling_20261204";build.mkdir(parents=True,exist_ok=True)
libs=list((Path(torch.__file__).parent/"lib").glob("libgomp*"));assert len(libs)==1
cmd=["g++","-shared","-fPIC","-O2","-fopenmp",str(HERE/"binding.cpp"),str(libs[0]),"-Wl,-rpath,"+str(libs[0].parent),"-o",str(build/"binding.so")]
subprocess.run(cmd,check=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
snapshot=HERE/"frozen_inputs";snapshot.mkdir(exist_ok=True)
prior=json.loads((ROOT/"reports/kda_system/decode_custom_20261202/publication_check.json").read_text())
deps=list(prior["dependency_sha256"])
deps += [".cache/torch_extensions/kda_paper_prefill_20261203/kda_paper_prefill_20261203.so",
 ".cache/torch_extensions/kda_state_io_cw_20261202/kda_state_io_cw_20261202.so",
 "research/kda_system/prefill_paper_20261203/generated/graph.cpp","research/kda_system/prefill_paper_20261203/generated/receipt.json",
 "research/kda_system/decode_custom_20261202/decode.cpp","research/kda_system/decode_custom_20261202/common.py",
 "reports/kda_system/prefill_paper_20261203/prefill_main.csv","reports/kda_system/decode_paper_20261203/decode_main.csv"]
manifest={}
for rel in sorted(set(deps)):
 p=ROOT/rel;assert p.is_file(),rel
 manifest[rel]=sha(p)
 if p.suffix in (".py",".cpp",".inc",".json",".csv"):
  q=snapshot/rel;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(p.read_bytes())
manifest["binding_source"]=sha(HERE/"binding.cpp");manifest["binding_binary"]=sha(build/"binding.so")
(snapshot/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
for p in HERE.rglob("*.py"):
 if "__pycache__" not in p.parts:ast.parse(p.read_text(),filename=str(p))
print("CORE_STUDY_PREPARED",flush=True)
