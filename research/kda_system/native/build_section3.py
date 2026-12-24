"""Docker-only isolated diagnostics; production binaries stay untouched."""
from pathlib import Path
import os, json, hashlib
assert Path("/.dockerenv").exists(),"Build in Docker"
os.environ.setdefault("MAX_JOBS","2")
import torch
from torch.utils.cpp_extension import load
P=Path(__file__).resolve().parent
B=P.parent/"build/native/section3_diag";B.mkdir(parents=True,exist_ok=True)
common=["-O3","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"]
recipes={
 "kda_section3_gpu":("gpu_baseline.cpp",common+["-DAMX_SECTION3_DIAG","-Dkda_paper_gpu_v7=kda_section3_gpu"]),
 "kda_section3_private":("prefill_private.cpp",common+["-std=c++20","-DAMX_KDA_SCRATCH_AUDIT","-DAMX_SECTION3_DIAG"]),
 "kda_section3_tools":("section3_tools.cpp",common),
}
receipt={"torch":torch.__version__,"libraries":{}}
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for name,(source,flags) in recipes.items():
 out=B/name;out.mkdir(exist_ok=True)
 binary=load(name=name,sources=[str(P/source)],build_directory=str(out),
  extra_include_paths=[str(P)],extra_cflags=flags,extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
 receipt["libraries"][name]={"binary":str(binary),"binary_sha256":sha(binary),"flags":flags,"source_sha256":sha(P/source)}
receipt["sources"]={p.name:sha(p) for p in P.iterdir() if p.suffix in (".cpp",".inc",".py")}
(B/"manifest.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("SECTION3_DIAGNOSTICS_BUILD_COMPLETE",flush=True)
