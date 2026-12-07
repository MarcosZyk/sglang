"""Build observer-only profile library for current one/two-owner A3B KDA core."""
from pathlib import Path
import hashlib
import json
import os

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
BASE = ROOT / ".cache/torch_extensions/kda_cache_vecnorm_profile_20261201"
HERE = Path(__file__).resolve().parent
NAME = "kda_headsplit_profile"
BUILD = ROOT / ".cache/torch_extensions" / (NAME + "_20261201")
BUILD.mkdir(parents=True, exist_ok=True)
source = BASE / "kda_cache_vecnorm_profile.cpp"
helper = BASE / "cache_helpers.inc"
inc = HERE / "split_head_profile.inc"
base_text = source.read_text()
old = "      if(tune&2)blocked_delta(z.kb.data(),z.delta.data(),m,D,C,D);else{"
assert base_text.count(old) == 2
# Phase 13 separates the shared outgoing weighted-key production from
# value-dependent delta packing (phase 10) in the frozen baseline.
base_text = base_text.replace(old, "      KC_TICK(13);\n" + old)
generated = (base_text.replace("kda_cache_vecnorm_profile", NAME)
             + "\n" + inc.read_text().replace("kda_cache", NAME))
helper_text = helper.read_text()
assert helper_text.count("KC_NPHASE=13,KC_FIELDS=23") == 1
helper_text = helper_text.replace("KC_NPHASE=13,KC_FIELDS=23",
                                  "KC_NPHASE=14,KC_FIELDS=24")
generated_helper = helper_text.replace("kda_cache_vecnorm_profile", NAME)
generated_source = BUILD / (NAME + ".cpp")
generated_include = BUILD / "cache_helpers.inc"
generated_source.write_text(generated)
generated_include.write_text(generated_helper)
os.environ["MAX_JOBS"] = "4"
from torch.utils.cpp_extension import load
flags = ["-O3", "-std=c++20", "-march=native", "-DCPU_CAPABILITY_AVX512",
         "-fopenmp", "-DKC_PROFILE"]
binary = load(name=NAME, sources=[str(generated_source)],
              build_directory=str(BUILD), extra_include_paths=[str(BUILD)],
              extra_cflags=flags, extra_ldflags=["-fopenmp"],
              is_python_module=False, verbose=True)
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
receipt = dict(base_source_sha256=sha(source), base_helper_sha256=sha(helper),
               split_source_sha256=sha(inc), generated_source_sha256=sha(generated_source),
               generated_helper_sha256=sha(generated_include), binary_sha256=sha(binary),
               flags=flags, baseline_phase_13="outgoing_weighted_key")
(BUILD / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("HEAD_SPLIT_PROFILE_BUILD_COMPLETE", json.dumps(receipt), flush=True)
