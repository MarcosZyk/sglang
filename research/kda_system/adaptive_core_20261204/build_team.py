"""Build only the isolated adaptive namespace; retain the frozen S3 binary."""
from pathlib import Path
import hashlib,json,os
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
OLD=ROOT/"research/kda_system/core_scaling_20261204"
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
manifest=json.loads((OLD/"frozen_geometry/manifest.json").read_text())
original=OLD/"frozen_geometry/kda_head_reuse_20261202.cpp"
assert sha(original)==manifest[".cache/torch_extensions/kda_head_reuse_20261202/kda_head_reuse_20261202.cpp"]
assert sha(ROOT/".cache/torch_extensions/kda_head_reuse_20261202/kda_head_reuse_20261202.cpp")==sha(original)
s=original.read_text();prefix=s.split("namespace kda_head_reuse {",1)[0]
fragment="namespace kda_budget_team {"+s.split("namespace kda_head_reuse {",1)[1].split("// scope:",1)[0]
fragment=fragment.replace("std::array<std::unique_ptr<kda_cache_vecnorm_prefill::RowWork>,3>","std::array<std::unique_ptr<kda_cache_vecnorm_prefill::RowWork>,4>")
assert fragment.count("const int slot=RV==128?0:(RV==64?1:2);")==1
fragment=fragment.replace("const int slot=RV==128?0:(RV==64?1:2);","const int slot=RV==128?0:(RV==64?1:(RV==48?2:3));")
solve="""inline void solve48(float* delta,const float* a,const float* inter,
 const BF* v,const float* beta,int m,int64_t vs,int64_t H,int h) {
 for(int i=0;i<m;++i) {
  const auto b=_mm512_set1_ps(beta[int64_t(i)*H+h]);__m512 x[3];
  for(int z=0;z<3;++z)x[z]=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs+z*16),_mm512_loadu_ps(inter+i*48+z*16)));
  for(int j=0;j<i;++j) {
   const auto c=_mm512_set1_ps(a[i*C+j]);
   for(int z=0;z<3;++z)x[z]=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*48+z*16),x[z]);
  }
  for(int z=0;z<3;++z)_mm512_storeu_ps(delta+i*48+z*16,x[z]);
 }
}
"""
assert fragment.count("inline void consume(")==1
fragment=fragment.replace("inline void consume(",solve+"\ninline void consume(")
a="else solve32(z.delta.data(),p.a,z.inter.data(),values,beta,m,vs,H,h);"
assert fragment.count(a)==1
fragment=fragment.replace(a,"else if(RV==32)solve32(z.delta.data(),p.a,z.inter.data(),values,beta,m,vs,H,h);\n  else solve48(z.delta.data(),p.a,z.inter.data(),values,beta,m,vs,H,h);")
source=(prefix+fragment+(HERE/"shared_team.inc").read_text()).replace("kda_cache_vecnorm","kda_budget_team_math")
assert source.count("TORCH_LIBRARY(")==1 and "TORCH_LIBRARY(kda_budget_team,m)" in source
generated=HERE/"generated_team";generated.mkdir(exist_ok=True)
cpp=generated/"adaptive.cpp";cpp.write_text(source)
helper=ROOT/".cache/torch_extensions/kda_head_reuse_20261202/cache_helpers.inc"
(generated/"cache_helpers.inc").write_bytes(helper.read_bytes())
os.environ["MAX_JOBS"]="1"
from torch.utils.cpp_extension import load
build=ROOT/".cache/torch_extensions/kda_budget_team_20261204";build.mkdir(parents=True,exist_ok=True)
flags=["-O3","-std=c++20","-march=native","-DCPU_CAPABILITY_AVX512","-DAMX_KDA_SCRATCH_AUDIT","-fopenmp","-fvisibility=hidden"]
binary=load(name="kda_budget_team_20261204",sources=[str(cpp)],build_directory=str(build),
 extra_include_paths=[str(generated)],extra_cflags=flags,extra_ldflags=["-fopenmp"],is_python_module=False,verbose=False)
native=json.loads((OLD/"frozen_inputs/manifest.json").read_text())
baseline=ROOT/".cache/torch_extensions/kda_head_reuse_20261202/kda_head_reuse_20261202.so"
assert sha(baseline)==native[str(baseline.relative_to(ROOT))]
receipt={"complete":True,"basis_commit":"28aab5b196","baseline_sha256":sha(baseline),"original_source_sha256":sha(original),
 "source_sha256":{p.name:sha(p) for p in (HERE/"shared_team.inc",HERE/"build_team.py",cpp,generated/"cache_helpers.inc")},
 "flags":flags,"binary_sha256":sha(binary),"namespace":"kda_budget_team","binary":str(binary)}
(build/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
(generated/"build_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("ADAPTIVE_BUILD_COMPLETE",json.dumps(receipt),flush=True)
