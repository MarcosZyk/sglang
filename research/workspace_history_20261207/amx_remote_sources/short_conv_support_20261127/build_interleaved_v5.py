"""Build fused decode for interleaved SGLang convolution states inside Docker."""
from pathlib import Path
import hashlib
import json
import os

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
SOURCE = ROOT / "research/kda_system/short_conv_support_20261127/direct_short_conv_interleaved_v5.cpp"
BUILD = ROOT / ".cache/torch_extensions/kda_short_conv_interleaved_v5_20261127"
BUILD.mkdir(parents=True, exist_ok=True)
os.environ["MAX_JOBS"] = "4"
from torch.utils.cpp_extension import load
binary = load(
    name="kda_short_conv_interleaved_v5_20261127",
    sources=[str(SOURCE)],
    build_directory=str(BUILD),
    extra_cflags=["-O3", "-march=native", "-fopenmp"],
    extra_ldflags=["-fopenmp"],
    is_python_module=False,
    verbose=True,
)
receipt = {
    "complete": True,
    "source": str(SOURCE.relative_to(ROOT)),
    "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    "binary": str(Path(binary).relative_to(ROOT)),
    "binary_sha256": hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
    "cflags": ["-O3", "-march=native", "-fopenmp"],
}
(BUILD / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
