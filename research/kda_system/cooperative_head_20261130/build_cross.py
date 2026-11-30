"""Build a same-source negative control with adjacent OpenMP thread IDs paired."""
from pathlib import Path
import hashlib
import json
import os
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
HERE=Path(__file__).resolve().parent
BASE=ROOT/".cache/torch_extensions/kda_cache_vecnorm_20261201"
SOURCE=BASE/"kda_cache_vecnorm.cpp"
HELPER=BASE/"cache_helpers.inc"
NAME="kda_cache_cross_experiment"
BUILD=ROOT/".cache/torch_extensions/kda_cache_cross_20261130"
BUILD.mkdir(parents=True,exist_ok=True)
candidate=(HERE/"cooperative_head.inc").read_text()
sorting="""        std::sort(order.begin(),order.begin()+actual,[&](int a,int b){
          if(domain[a]!=domain[b])return domain[a]<domain[b];
          return cpus[a]<cpus[b];
        });"""
assert candidate.count(sorting)==1
candidate=candidate.replace(sorting,"        // Negative control: adjacent OpenMP IDs cross the interleaved domains.")
candidate=candidate.replace("kda_cache_vecnorm","kda_cache_crossbase")
candidate=candidate.replace("kda_cache_team","kda_cache_team_cross")
generated=BUILD/(NAME+".cpp")
generated_helper=BUILD/"cache_helpers.inc"
generated.write_text(SOURCE.read_text().replace("kda_cache_vecnorm","kda_cache_crossbase")+
                     "\n"+candidate)
generated_helper.write_text(HELPER.read_text().replace("kda_cache_vecnorm","kda_cache_crossbase"))
os.environ["MAX_JOBS"]="4"
from torch.utils.cpp_extension import load
flags=["-O3","-std=c++20","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"]
binary=load(name=NAME,sources=[str(generated)],build_directory=str(BUILD),
            extra_include_paths=[str(BUILD)],extra_cflags=flags,
            extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
receipt=dict(base_source_sha256=sha(SOURCE),
             candidate_source_sha256=sha(HERE/"cooperative_head.inc"),
             generated_sha256=sha(generated),binary_sha256=sha(binary),flags=flags)
(BUILD/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("CROSS_BUILD_COMPLETE",json.dumps(receipt),flush=True)
