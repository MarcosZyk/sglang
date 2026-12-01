"""Build the same cooperative core with only its own operator registration."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
HERE = Path(__file__).resolve().parent
BASE = ROOT / ".cache/torch_extensions/kda_cache_vecnorm_20261201"
SOURCE = BASE / "kda_cache_vecnorm.cpp"
HELPER = BASE / "cache_helpers.inc"
if not SOURCE.exists() or not HELPER.exists():
    subprocess.run([sys.executable,
                    str(ROOT / "research/kda_system/avx_norm_v1_20261201/build_vecnorm.py")],
                   check=True)
source = SOURCE.read_text()
marker = "TORCH_LIBRARY(kda_cache_vecnorm,m){"
assert source.count(marker) == 1
prefix, suffix = source.split(marker, 1)
assert "TORCH_LIBRARY_IMPL(kda_cache_vecnorm,CPU,m)" in suffix
assert suffix.rstrip().endswith("}")
candidate = ROOT / "research/kda_system/cooperative_head_20261130/cooperative_head.inc"
NAME = "kda_cache_team_only_e2e_20261201"
BUILD = ROOT / ".cache/torch_extensions" / NAME
BUILD.mkdir(parents=True, exist_ok=True)
generated = BUILD / (NAME + ".cpp")
generated.write_text(prefix + "\n" + candidate.read_text())
(BUILD / "cache_helpers.inc").write_text(HELPER.read_text())
os.environ["MAX_JOBS"] = "4"
from torch.utils.cpp_extension import load
flags = ["-O3", "-std=c++20", "-march=native", "-DCPU_CAPABILITY_AVX512", "-fopenmp"]
binary = load(name=NAME, sources=[str(generated)], build_directory=str(BUILD),
              extra_include_paths=[str(BUILD)], extra_cflags=flags,
              extra_ldflags=["-fopenmp"], is_python_module=False, verbose=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
receipt = {
    "test_only": True,
    "base_source_sha256": sha(SOURCE),
    "candidate_sha256": sha(candidate),
    "generated_sha256": sha(generated),
    "binary_sha256": sha(binary),
    "change_from_candidate": "Remove only the duplicate kda_cache_vecnorm registration blocks",
    "flags": flags,
}
(BUILD / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("COOP_TEAM_ONLY_BUILD_COMPLETE", json.dumps(receipt), flush=True)
