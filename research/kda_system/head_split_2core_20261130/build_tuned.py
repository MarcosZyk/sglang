"""Build the exploratory split-head kernel in the established A3B Docker image."""
from pathlib import Path
import hashlib
import json
import os
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
BASE=ROOT/".cache/torch_extensions/kda_cache_vecnorm_20261201"
HERE=Path(__file__).resolve().parent
BUILD=ROOT/".cache/torch_extensions/kda_headsplit_tuned_20261130"
BUILD.mkdir(parents=True,exist_ok=True)
source=BASE/"kda_cache_vecnorm.cpp"
helper=BASE/"cache_helpers.inc"
inc=HERE/"split_head_tuned.inc"
generated=(source.read_text().replace("kda_cache_vecnorm","kda_headsplit_tuned")
           + "\n" + inc.read_text().replace("kda_cache","kda_headsplit_tuned"))
generated_helper=helper.read_text().replace("kda_cache_vecnorm","kda_headsplit_tuned")
generated_source=BUILD/"kda_headsplit_tuned.cpp"
generated_include=BUILD/"cache_helpers.inc"
generated_source.write_text(generated)
generated_include.write_text(generated_helper)
os.environ["MAX_JOBS"]="4"
from torch.utils.cpp_extension import load
flags=["-O3","-std=c++20","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"]
binary=load(name="kda_headsplit_tuned",sources=[str(generated_source)],
            build_directory=str(BUILD),extra_include_paths=[str(BUILD)],
            extra_cflags=flags,extra_ldflags=["-fopenmp"],is_python_module=False,
            verbose=True)
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
receipt=dict(base_source_sha256=sha(source),base_helper_sha256=sha(helper),
             split_source_sha256=sha(inc),generated_source_sha256=sha(generated_source),
             binary_sha256=sha(binary),flags=flags)
(BUILD/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("HEAD_SPLIT_BUILD_COMPLETE",json.dumps(receipt),flush=True)
