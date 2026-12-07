"""Isolated second tuning round: bound compiler live ranges without FP reassociation."""
from pathlib import Path
import datetime,hashlib,json,os
assert Path("/.dockerenv").exists()
R=Path("/workspace");S=R/"research/kda_system/cache_tuning_20261111/v2";O=R/"reports/kda_system/cache_tuning_20261111"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
previous=json.loads((O/"BUILD.json").read_text())
for name,h in previous["hashes"].items():assert sha(R/name)==h,name
s=(S.parent/"kda_cache.cpp").read_text()
assert s.count("tune<512")==2;s=s.replace("tune<512","tune<1024")
assert s.count("if(cache_variant&4)kc_coeff_regs(")==2
s=s.replace("if(cache_variant&4)kc_coeff_regs(","if(cache_variant&16)kc_coeff_barrier(z.coeff.data(),z.a.data(),z.q.data(),z.k.data(),z.e.data(),bet+int64_t(start)*H,m,C,H,h);else if(cache_variant&4)kc_coeff_regs(")
s=s.replace("kc_","kcb_").replace("KC_","KCB_")
os.environ["MAX_JOBS"]="1"
import torch
torch.set_num_threads(1)
from torch.utils.cpp_extension import load
flags=["-O3","-std=c++20","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"]
binaries={}
for name,profile in [("kda_cache_v2",False),("kda_cache_v2_profile",True)]:
 cpp=S/(name+".cpp");cpp.write_text(s.replace("kda_cache",name))
 B=R/".cache/torch_extensions"/(name+"_20261111");B.mkdir(parents=True,exist_ok=True)
 load(name=name,sources=[str(cpp)],build_directory=str(B),extra_cflags=flags+(["-DKCB_PROFILE"] if profile else []),extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
 binaries[name]=str((B/(name+".so")).relative_to(R))
record=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),binaries=binaries,compile_flags=flags,previous_build_sha256=sha(O/"BUILD.json"),
 hashes={str(p.relative_to(R)):sha(p) for p in [Path(__file__),S/"cache_helpers.inc",S/"kda_cache_v2.cpp",S/"kda_cache_v2_profile.cpp"]+[R/x for x in binaries.values()]},
 scope="Second isolated source/binary. Empty compiler barriers constrain temporary live ranges; they emit no fence or arithmetic, preserving FP operation order.")
(O/"BUILD_V2.json").write_text(json.dumps(record,indent=2)+"\n");print("V2 BUILT",json.dumps(record),flush=True)
