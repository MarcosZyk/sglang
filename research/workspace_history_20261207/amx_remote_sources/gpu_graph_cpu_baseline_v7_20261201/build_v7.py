"""Build GPU-flow CPU baseline V7 with vector BF16 scale/store."""
from pathlib import Path
import hashlib
import json
import os

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
SOURCE = ROOT / "research/kda_system/gpu_graph_cpu_baseline_v7_20261201/kda_gpu_port_v7.cpp"
BUILD = ROOT / ".cache/torch_extensions/kda_gpu_port_v7_20261201"
BUILD.mkdir(parents=True, exist_ok=True)
os.environ["MAX_JOBS"] = "4"
from torch.utils.cpp_extension import load
flags = ["-O3", "-march=native", "-DCPU_CAPABILITY_AVX512", "-fopenmp"]
binary = load(
    name="kda_gpu_port_v7",
    sources=[str(SOURCE)],
    build_directory=str(BUILD),
    extra_cflags=flags,
    extra_ldflags=["-fopenmp"],
    is_python_module=False,
    verbose=True,
)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
receipt = dict(source_sha256=sha(SOURCE),binary_sha256=sha(binary),flags=flags)
(BUILD / "receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("BASELINE_V7_BUILD_COMPLETE",json.dumps(receipt),flush=True)
