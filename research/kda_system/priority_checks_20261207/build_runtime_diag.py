"""Build isolated OpenMP diagnostics after the serving experiments. Docker only."""
from pathlib import Path
import hashlib,json,os
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent
os.environ["MAX_JOBS"]="4"
from torch.utils.cpp_extension import load
import torch
name="kda_runtime_diag_20261207";dest=Path("/workspace/.cache/torch_extensions")/name
dest.mkdir(parents=True,exist_ok=True)
flags=["-O3","-march=native","-fopenmp"]
binary=load(name=name,sources=[str(HERE/"runtime_diag.cpp")],build_directory=str(dest),
 extra_cflags=flags,extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
libraries={line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
 if any(lib in line for lib in ("libgomp","libiomp","libomp.so"))}
result={"complete":True,"source_sha256":sha(HERE/"runtime_diag.cpp"),
 "builder_sha256":sha(__file__),"binary":str(binary),"binary_sha256":sha(binary),
 "flags":flags,"torch_parallel_info":torch.__config__.parallel_info(),
 "openmp_libraries":{p:sha(p) for p in libraries},
 "scope":"Runtime-only diagnostics, separate from AMX/native decode implementation and all serving samples."}
(HERE/"runtime_diag_build_receipt.json").write_text(json.dumps(result,indent=2)+"\n")
print("PRIORITY_RUNTIME_DIAG_BUILD_COMPLETE",result["binary_sha256"],flush=True)
