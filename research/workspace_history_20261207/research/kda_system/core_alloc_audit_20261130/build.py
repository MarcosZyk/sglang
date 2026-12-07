"""Build an allocation-only control of the frozen GPU-flow CPU port in Docker."""
from pathlib import Path
import hashlib
import json
import os

assert Path("/.dockerenv").exists()
root = Path("/workspace")
source = root / "research/kda_system/core_alloc_audit_20261130/kda_gpu_port_v5_scratch_reuse.cpp"
build = root / ".cache/torch_extensions/kda_gpu_port_v5_scratch_reuse_20261130"
build.mkdir(parents=True, exist_ok=True)
os.environ["MAX_JOBS"] = "4"

from torch.utils.cpp_extension import load

flags = ["-O3", "-march=native", "-DCPU_CAPABILITY_AVX512", "-fopenmp"]
binary = load(
    name="kda_gpu_port_v5_scratch_reuse",
    sources=[str(source)],
    build_directory=str(build),
    extra_cflags=flags,
    extra_ldflags=["-fopenmp"],
    is_python_module=False,
    verbose=True,
)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
receipt = {
    "source_sha256": sha(source),
    "binary_sha256": sha(binary),
    "binary": str(Path(binary).relative_to(root)),
    "flags": flags,
}
out = root / "reports/kda_system/core_alloc_audit_20261130"
out.mkdir(parents=True, exist_ok=True)
(out / "build.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2), flush=True)
