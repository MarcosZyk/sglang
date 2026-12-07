"""Observer-only L1 diagnostic extension, isolated from serving binaries."""
from pathlib import Path
import hashlib,json,os
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent
out=Path("/workspace/.cache/torch_extensions/kda_decode_l1_diag_20261207");out.mkdir(parents=True,exist_ok=True)
os.environ["MAX_JOBS"]="2"
from torch.utils.cpp_extension import load
binary=load(name="kda_decode_l1_diag",sources=[str(HERE/"decode_l1_diag.cpp")],build_directory=str(out),
 extra_cflags=["-O3","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"],extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
(out/"receipt.json").write_text(json.dumps({"source_sha256":hashlib.sha256((HERE/"decode_l1_diag.cpp").read_bytes()).hexdigest(),
 "binary_sha256":hashlib.sha256(Path(binary).read_bytes()).hexdigest(),"scope":"Frozen decode recurrence functions, no serving binary edits"},indent=2)+"\n")
