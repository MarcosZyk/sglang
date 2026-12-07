"""Build the single-entry KDA CPU operator inside Docker."""
from pathlib import Path
import hashlib
import json
import os

assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
SOURCE=ROOT/"research/kda_system/short_conv_support_20261127/unified_operator_20261128/kda_unified_v2.cpp"
BUILD=ROOT/".cache/torch_extensions/kda_unified_cpu_v2_20261128"
BUILD.mkdir(parents=True,exist_ok=True)
os.environ["MAX_JOBS"]="4"
from torch.utils.cpp_extension import load
binary=load(
    name="kda_unified_cpu_v2_20261128",
    sources=[str(SOURCE)],
    build_directory=str(BUILD),
    extra_cflags=["-O3","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"],
    extra_ldflags=["-fopenmp"],
    is_python_module=False,
    verbose=True,
)
receipt=dict(complete=True,source=str(SOURCE.relative_to(ROOT)),
             source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
             binary=str(Path(binary).relative_to(ROOT)),
             binary_sha256=hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
             flags=["-O3","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"])
(BUILD/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("KDA_UNIFIED_BUILD_COMPLETE",json.dumps(receipt),flush=True)
