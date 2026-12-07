"""Build the isolated A/B wrapper in the validated AMX Docker image."""
from pathlib import Path
import hashlib
import json
import os

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
SOURCE = Path(__file__).resolve().parent / "kda_graph_ab_v2.cpp"
BUILD = ROOT / ".cache/torch_extensions/kda_graph_ab_v2_20261201"
BUILD.mkdir(parents=True, exist_ok=True)
os.environ["MAX_JOBS"] = "4"
from torch.utils.cpp_extension import load

flags = ["-O3", "-march=native", "-DCPU_CAPABILITY_AVX512", "-fopenmp"]
binary = load(
    name="kda_graph_ab_v2_20261201",
    sources=[str(SOURCE)],
    build_directory=str(BUILD),
    extra_cflags=flags,
    extra_ldflags=["-fopenmp"],
    is_python_module=False,
    verbose=True,
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


dependencies = {
    "gpu_port_v7": ROOT / ".cache/torch_extensions/kda_gpu_port_v7_20261201/kda_gpu_port_v7.so",
    "amx_candidate": ROOT / ".cache/torch_extensions/kda_cache_vecnorm_20261201/kda_cache_vecnorm.so",
    "short_conv": ROOT / ".cache/torch_extensions/kda_short_conv_fused_v2_20261128/kda_short_conv_fused_v2_20261128.so",
}
receipt = {
    "source_sha256": sha(SOURCE),
    "binary_sha256": sha(binary),
    "dependencies": {key: sha(path) for key, path in dependencies.items()},
    "flags": flags,
}
(BUILD / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("KDA_GRAPH_AB_BUILD_COMPLETE", json.dumps(receipt), flush=True)
