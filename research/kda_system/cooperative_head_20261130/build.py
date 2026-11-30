"""Build the isolated cooperative-head prefill candidate in the A3B Docker image."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys

assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
HERE=Path(__file__).resolve().parent
BASE=ROOT/".cache/torch_extensions/kda_cache_vecnorm_20261201"
SOURCE=BASE/"kda_cache_vecnorm.cpp"
HELPER=BASE/"cache_helpers.inc"
if not SOURCE.exists() or not HELPER.exists():
    subprocess.run([sys.executable,
        str(ROOT/"research/kda_system/avx_norm_v1_20261201/build_vecnorm.py")],
        check=True)
NAME="kda_cache_team_experiment"
BUILD=ROOT/".cache/torch_extensions/kda_cache_team_20261130"
BUILD.mkdir(parents=True,exist_ok=True)
candidate=HERE/"cooperative_head.inc"
generated=BUILD/(NAME+".cpp")
generated_helper=BUILD/"cache_helpers.inc"
generated.write_text(SOURCE.read_text()+"\n"+candidate.read_text())
generated_helper.write_text(HELPER.read_text())
os.environ["MAX_JOBS"]="4"
from torch.utils.cpp_extension import load
flags=["-O3","-std=c++20","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"]
binary=load(name=NAME,sources=[str(generated)],build_directory=str(BUILD),
            extra_include_paths=[str(BUILD)],extra_cflags=flags,
            extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
receipt=dict(base_source_sha256=sha(SOURCE),base_helper_sha256=sha(HELPER),
             candidate_sha256=sha(candidate),generated_sha256=sha(generated),
             binary_sha256=sha(binary),flags=flags)
(BUILD/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("TEAM_BUILD_COMPLETE",json.dumps(receipt),flush=True)
