"""Build observer-only V7 subphase instrumentation inside A3B Docker."""
from pathlib import Path
import hashlib
import json
import os

assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
HERE=Path(__file__).resolve().parent
NAME="kda_gpu_port_v7_detail"
SOURCE=HERE/(NAME+".cpp")
BUILD=ROOT/".cache/torch_extensions"/(NAME+"_20261130")
BUILD.mkdir(parents=True,exist_ok=True)
os.environ["MAX_JOBS"]="4"
from torch.utils.cpp_extension import load
flags=["-O3","-std=c++20","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"]
binary=load(name=NAME,sources=[str(SOURCE)],build_directory=str(BUILD),
            extra_cflags=flags,extra_ldflags=["-fopenmp"],
            is_python_module=False,verbose=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
receipt=dict(source_sha256=sha(SOURCE),binary_sha256=sha(binary),flags=flags)
(BUILD/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("V7_DETAIL_BUILD_COMPLETE",json.dumps(receipt),flush=True)
