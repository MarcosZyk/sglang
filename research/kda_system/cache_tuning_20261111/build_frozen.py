"""Build the frozen AMX recurrent candidate without historical generation inputs.

Run inside the validated Docker image with this checkout mounted at /workspace.
The active A3B GPU-flow baseline does not load this library.
"""
from pathlib import Path
import hashlib
import json
import os

assert Path("/.dockerenv").exists()
root = Path("/workspace")
source = root / "research/kda_system/cache_tuning_20261111/kda_cache.cpp"
helper = source.with_name("cache_helpers.inc")
build = root / ".cache/torch_extensions/kda_cache_20261111"
build.mkdir(parents=True, exist_ok=True)
os.environ["MAX_JOBS"] = "4"

from torch.utils.cpp_extension import load

flags = ["-O3", "-std=c++20", "-march=native", "-DCPU_CAPABILITY_AVX512", "-fopenmp"]
binary = load(
    name="kda_cache",
    sources=[str(source)],
    extra_include_paths=[str(source.parent)],
    extra_cflags=flags,
    extra_ldflags=["-fopenmp"],
    build_directory=str(build),
    is_python_module=False,
    verbose=True,
)

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

receipt = {
    "source_sha256": sha256(source),
    "helper_sha256": sha256(helper),
    "binary_sha256": sha256(binary),
    "flags": flags,
}
(build / "frozen_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2), flush=True)
