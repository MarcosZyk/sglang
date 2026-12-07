"""Build a negative control that keeps each head's rank-0 CPU and rotates rank-1 peers."""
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
NAME="kda_cache_partner_experiment"
BUILD=ROOT/".cache/torch_extensions/kda_cache_partner_20261130"
BUILD.mkdir(parents=True,exist_ok=True)
candidate=(HERE/"cooperative_head.inc").read_text()
original="""        for(int i=0;i<team_count*pv;++i) {
          team_of[order[i]]=i/int(pv);
          rank_of[order[i]]=i%int(pv);
        }"""
replacement="""        TORCH_CHECK(pv==2,"partner negative control requires pv=2");
        const int shift=(team_count+2)/3;
        for(int i=0;i<team_count;++i) {
          const int owner=order[2*i];
          const int peer=order[2*((i+shift)%team_count)+1];
          team_of[owner]=i;rank_of[owner]=0;
          team_of[peer]=i;rank_of[peer]=1;
        }"""
assert candidate.count(original)==1
candidate=candidate.replace(original,replacement)
candidate=candidate.replace("kda_cache_vecnorm","kda_cache_partnerbase")
candidate=candidate.replace("kda_cache_team","kda_cache_team_partner")
generated=BUILD/(NAME+".cpp")
generated_helper=BUILD/"cache_helpers.inc"
generated.write_text(SOURCE.read_text().replace("kda_cache_vecnorm","kda_cache_partnerbase")+
                     "\n"+candidate)
generated_helper.write_text(HELPER.read_text().replace("kda_cache_vecnorm","kda_cache_partnerbase"))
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
print("PARTNER_BUILD_COMPLETE",json.dumps(receipt),flush=True)
