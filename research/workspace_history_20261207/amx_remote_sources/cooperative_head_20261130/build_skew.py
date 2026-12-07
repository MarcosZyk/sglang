"""Build a test-only team candidate with deliberate rank skew around barriers."""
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
NAME = "kda_cache_team_skew_20261201"
BUILD = ROOT / ".cache/torch_extensions" / NAME
BUILD.mkdir(parents=True, exist_ok=True)
candidate = (HERE / "cooperative_head.inc").read_text()
before = """            barriers[team].wait(int(pv),profile?&wait_ns:nullptr);
            for(int c=0;c<wc;++c) {"""
after = """            // Test-only: alternate the delayed consumer to stress buffer reuse.
            barriers[team].wait(int(pv),profile?&wait_ns:nullptr);
            if (rank == ((first/W)&1))
              std::this_thread::sleep_for(std::chrono::microseconds(250));
            for(int c=0;c<wc;++c) {"""
assert candidate.count(before) == 1
candidate = candidate.replace(before, after)
generated = BUILD / (NAME + ".cpp")
generated.write_text(SOURCE.read_text() + "\n#include <chrono>\n#include <thread>\n" + candidate)
(BUILD / "cache_helpers.inc").write_text(HELPER.read_text())
os.environ["MAX_JOBS"] = "4"
from torch.utils.cpp_extension import load
flags = ["-O3", "-std=c++20", "-march=native", "-DCPU_CAPABILITY_AVX512", "-fopenmp"]
binary = load(name=NAME, sources=[str(generated)], build_directory=str(BUILD),
              extra_include_paths=[str(BUILD)], extra_cflags=flags,
              extra_ldflags=["-fopenmp"], is_python_module=False, verbose=True)
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
receipt = {
    "test_only": True,
    "base_candidate_sha256": sha(HERE / "cooperative_head.inc"),
    "generated_sha256": sha(generated),
    "binary_sha256": sha(binary),
    "delay_us": 250,
    "flags": flags,
}
(BUILD / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("SKEW_BUILD_COMPLETE", json.dumps(receipt), flush=True)
