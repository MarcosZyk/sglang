"""Isolated address-layout experiment: Delta row strides512 versus576 bytes."""
from pathlib import Path
import datetime,hashlib,json,os
assert Path("/.dockerenv").exists()
R=Path("/workspace");S=R/"research/kda_system/cache_tuning_20261111/v3";O=R/"reports/kda_system/cache_tuning_20261111"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
previous=json.loads((O/"BUILD.json").read_text())
for name,h in previous["hashes"].items():assert sha(R/name)==h,name
s=(S.parent/"kda_cache.cpp").read_text()
def change(old,new,count):
 global s
 assert s.count(old)==count,(old[:100],s.count(old),count)
 s=s.replace(old,new)
change("bool direct_incoming=false)","bool direct_incoming=false,bool pad_delta=false)",1)
change("delta(short_only?0:C*D)","delta(short_only?0:pad_delta?C*(D+16):C*D)",1)
change("tune<512","tune<2048",2)
change("canonical_only,(cache_variant&8)&&canonical_only);","canonical_only,(cache_variant&8)&&canonical_only,bool(cache_variant&32));",2)
change("int m=std::min(C,cp[n+1]-start);KC_RESET();","int m=std::min(C,cp[n+1]-start);int delta_ld=(canonical&&(cache_variant&32))?D+16:D;KC_RESET();",2)
change("std::fill(z.delta.begin()+m*D,z.delta.end(),0.f);","std::fill(z.delta.begin()+m*delta_ld,z.delta.end(),0.f);",2)
change("if(cache_variant&3) {","if((cache_variant&3)||(cache_variant&32)) {",2)
change("switch(cache_variant&3){","switch((cache_variant&3)?(cache_variant&3):1){",2)
for P in [128,64,32]:
 change(f"kc_solve_{P}(z.delta.data(),z.a.data(),z.inter.data(),vv,bb,m,C,vs,H,h);",f"kc_solve_{P}(z.delta.data(),z.a.data(),z.inter.data(),vv,bb,m,C,vs,H,h,delta_ld);",2)
change("z.delta.data(),D,z.inter.data()+m*D","z.delta.data(),delta_ld,z.inter.data()+m*D",2)
change("blocked_delta(z.kb.data(),z.delta.data(),m,D,C,D);","blocked_delta(z.kb.data(),z.delta.data(),m,D,C,delta_ld);",2)
change("for(int lane=0;lane<16;++lane)offsets[lane]=lane*D;auto offv=_mm512_load_si512(offsets);","for(int lane=0;lane<16;++lane)offsets[lane]=lane*delta_ld;auto offv=_mm512_load_si512(offsets);",2)
change("z.delta.data()+j*D+value,4)","z.delta.data()+j*delta_ld+value,4)",2)
# Both the blocked and gather producers honor the padded physical stride.
s=s.replace("kc_","kcc_").replace("KC_","KCC_")
os.environ["MAX_JOBS"]="1"
import torch
torch.set_num_threads(1)
from torch.utils.cpp_extension import load
flags=["-O3","-std=c++20","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"]
binaries={}
for name,profile in [("kda_cache_v3",False),("kda_cache_v3_profile",True)]:
 cpp=S/(name+".cpp");cpp.write_text(s.replace("kda_cache",name))
 B=R/".cache/torch_extensions"/(name+"_20261111");B.mkdir(parents=True,exist_ok=True)
 load(name=name,sources=[str(cpp)],build_directory=str(B),extra_cflags=flags+(["-DKCC_PROFILE"] if profile else []),extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
 binaries[name]=str((B/(name+".so")).relative_to(R))
record=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),binaries=binaries,compile_flags=flags,previous_build_sha256=sha(O/"BUILD.json"),
 hashes={str(p.relative_to(R)):sha(p) for p in [Path(__file__),S/"cache_helpers.inc",S/"kda_cache_v3.cpp",S/"kda_cache_v3_profile.cpp"]+[R/x for x in binaries.values()]},
 scope="Only the canonical Delta physical row stride changes when bit32 is selected. Real KDA FP operation order, BF16 packing and state/output semantics are retained. Identical panels at fixed C isolate address layout.")
(O/"BUILD_V3.json").write_text(json.dumps(record,indent=2)+"\n");print("V3 BUILT",json.dumps(record),flush=True)
