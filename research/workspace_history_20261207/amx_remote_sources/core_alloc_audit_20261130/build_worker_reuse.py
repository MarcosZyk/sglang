"""Build an isolated worker-scratch-reuse control in Docker."""
from pathlib import Path
import hashlib, json, os
assert Path("/.dockerenv").exists()
root=Path("/workspace")
source=root/"research/kda_system/core_alloc_audit_20261130/kda_cache_worker_reuse.cpp"
helper=source.with_name("cache_helpers.inc")
build=root/".cache/torch_extensions/kda_cache_worker_reuse_20261130"
build.mkdir(parents=True,exist_ok=True)
os.environ["MAX_JOBS"]="4"
from torch.utils.cpp_extension import load
flags=["-O3","-std=c++20","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"]
binary=load(name="kda_cache_worker_reuse",sources=[str(source)],
 extra_include_paths=[str(source.parent)],extra_cflags=flags,
 extra_ldflags=["-fopenmp"],build_directory=str(build),
 is_python_module=False,verbose=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
receipt={"source_sha256":sha(source),"helper_sha256":sha(helper),
 "binary_sha256":sha(binary),"binary":str(Path(binary).relative_to(root)),"flags":flags}
out=root/"reports/kda_system/core_alloc_audit_20261130"
out.mkdir(parents=True,exist_ok=True)
(out/"build_worker_reuse.json").write_text(json.dumps(receipt,indent=2)+"\n")
print(json.dumps(receipt,indent=2),flush=True)
