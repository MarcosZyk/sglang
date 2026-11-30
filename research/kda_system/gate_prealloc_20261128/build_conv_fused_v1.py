"""Build the experimental fused prefill short-convolution operator inside Docker."""
from pathlib import Path
import hashlib, json, os
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
SOURCE=ROOT/"research/kda_system/gate_prealloc_20261128/direct_short_conv_fused_v1.cpp"
BUILD=ROOT/".cache/torch_extensions/kda_short_conv_fused_v1_20261128"
BUILD.mkdir(parents=True,exist_ok=True)
os.environ["MAX_JOBS"]="4"
from torch.utils.cpp_extension import load
binary=load(name="kda_short_conv_fused_v1_20261128",sources=[str(SOURCE)],
    build_directory=str(BUILD),
    extra_cflags=["-O3","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"],
    extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
receipt=dict(complete=True,source=str(SOURCE.relative_to(ROOT)),source_sha256=sha(SOURCE),
    binary=str(Path(binary).relative_to(ROOT)),binary_sha256=sha(binary),
    cflags=["-O3","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"])
(BUILD/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("FUSED_CONV_BUILD_COMPLETE",json.dumps(receipt),flush=True)
