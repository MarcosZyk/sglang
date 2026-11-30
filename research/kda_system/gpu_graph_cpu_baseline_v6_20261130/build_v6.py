"""Build the GPU-aligned CPU baseline inside the AMX Docker container."""
from pathlib import Path
import hashlib
import json
import os

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
SOURCE = Path(__file__).resolve().parent
BUILD_ROOT = ROOT / ".cache/torch_extensions"
os.environ["MAX_JOBS"] = "4"
from torch.utils.cpp_extension import load


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


flags = ["-O3", "-march=native", "-DCPU_CAPABILITY_AVX512", "-fopenmp"]
receipt = {"complete": False, "flags": flags, "modules": {}}
for name, source in (
    ("kda_gpu_port_v6_20261130", "kda_gpu_port_v6.cpp"),
    ("kda_gpu_graph_baseline_v6_20261130", "kda_gpu_graph_baseline_v6.cpp"),
):
    build = BUILD_ROOT / name
    build.mkdir(parents=True, exist_ok=True)
    binary = load(
        name=name,
        sources=[str(SOURCE / source)],
        build_directory=str(build),
        extra_cflags=flags,
        extra_ldflags=["-fopenmp"],
        is_python_module=False,
        verbose=True,
    )
    receipt["modules"][name] = {
        "source": str((SOURCE / source).relative_to(ROOT)),
        "source_sha256": sha(SOURCE / source),
        "binary": str(Path(binary).relative_to(ROOT)),
        "binary_sha256": sha(binary),
    }
receipt["complete"] = True
(SOURCE / "build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("KDA_GPU_GRAPH_V6_BUILD_COMPLETE", json.dumps(receipt), flush=True)
