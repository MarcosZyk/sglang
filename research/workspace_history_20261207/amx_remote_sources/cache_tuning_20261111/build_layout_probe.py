"""A phase-isolation wrapper linked to the already verified SIMD solve."""
from common import *
assert Path("/.dockerenv").exists()
import shutil
os.environ["MAX_JOBS"]="1"
import torch
torch.set_num_threads(1)
from torch.utils.cpp_extension import load
v3=json.loads((O/"BUILD_V3.json").read_text())
for name,h in v3["hashes"].items():assert sha(R/name)==h,name
B=R/".cache/torch_extensions/kda_layout_probe_20261111";B.mkdir(parents=True,exist_ok=True)
flags=["-O3","-std=c++20","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"]
lib=str(R/v3["binaries"]["kda_cache_v3"])
load(name="kda_layout_probe",sources=[str(S/"layout_probe.cpp")],build_directory=str(B),extra_cflags=flags,extra_ldflags=[lib,"-fopenmp","-Wl,-rpath,"+str(Path(lib).parent)],is_python_module=False,verbose=True)
receipt=dict(complete=True,binary=str((B/"kda_layout_probe.so").relative_to(R)),linked_solve_sha256=sha(Path(lib)),compile_flags=flags,
 hashes={str(p.relative_to(R)):sha(p) for p in [Path(__file__),S/"layout_probe.cpp",B/"kda_layout_probe.so",B/"build.ninja"]},
 scope="Phase only; the same64-byte-aligned backing allocation and input pointers are used for padded/unpadded views. Allocations and coefficient preparation are outside phase timing.")
write(O/"BUILD_LAYOUT_PROBE.json",receipt);print("LAYOUT PROBE BUILT",json.dumps(receipt),flush=True)
