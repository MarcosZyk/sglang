"""Build frozen, isolated cache alternatives and a separate observer binary."""
from pathlib import Path
import ast,datetime,hashlib,json,os,shutil
assert Path("/.dockerenv").exists()
R=Path("/workspace");S=R/"research/kda_system/cache_tuning_20261111";O=R/"reports/kda_system/cache_tuning_20261111"
O.mkdir(parents=True,exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
source=R/"research/kda_system/kda_flow.cpp"
original=source.read_text()
old_binary=R/".cache/torch_extensions/kda_flow/kda_flow.so"
assert sha(old_binary)=="ba56825866c04afeba14ac641ead415640443a10934a26f33d2d48c611b3a597"
freeze=O/"frozen_original";freeze.mkdir(exist_ok=True)
for p in [source,old_binary,old_binary.with_name("build.ninja")]:
 dst=freeze/p.name
 if dst.exists():assert sha(dst)==sha(p)
 else:shutil.copy2(p,dst)
def change(s,old,new,count):
 assert s.count(old)==count,(old[:100],s.count(old),count)
 return s.replace(old,new)
s=original
s=change(s,"Scratch(int C,bool short_only=false,bool canonical_only=false)","Scratch(int C,bool short_only=false,bool canonical_only=false,bool direct_incoming=false)",1)
s=change(s,",r(short_only?0:2*C*D)",",r(short_only?0:canonical_only&&direct_incoming?0:2*C*D)",1)
s=change(s,"// Independent CPU baseline", '#include "cache_helpers.inc"\n// Independent CPU baseline',1)
s=change(s,'TORCH_CHECK(tune>=0 && tune<=31,"tune0..31: packing plus focused scratch/initialization");','TORCH_CHECK(tune>=0 && tune<512,"low five tuning bits plus cache variant0..15");int cache_variant=int(tune>>5);tune&=31;',2)
s=change(s,"Scratch z(chunk,(tune&8)&&short_only,(tune&8)&&canonical_only);","Scratch z(chunk,(tune&8)&&short_only,(tune&8)&&canonical_only,(cache_variant&8)&&canonical_only);KC_TICK(0);",2)
old_solve="     // L delta = beta*(v - incoming prediction), unit-lower-triangular L.\n     for(int i=0;i<m;++i){\n      for(int d=0;d<D;++d)z.delta[i*D+d]=bet[(start+i)*H+h]*(float(vp[(start+i)*vs+h*vh+d])-z.inter[i*D+d]);\n      for(int j=0;j<i;++j)for(int d=0;d<D;d+=16){auto delta=_mm512_fnmadd_ps(_mm512_set1_ps(z.a[i*C+j]),_mm512_loadu_ps(z.delta.data()+j*D+d),_mm512_loadu_ps(z.delta.data()+i*D+d));_mm512_storeu_ps(z.delta.data()+i*D+d,delta);}\n     }\n"
new_solve="""     // Current-row residency; panel outer loop limits reusable Delta bytes.
     if(cache_variant&3) {
      const BF* vv=vp+int64_t(start)*vs+h*vh;
      const float* bb=bet+int64_t(start)*H;
      switch(cache_variant&3){
       case 1:kc_solve_128(z.delta.data(),z.a.data(),z.inter.data(),vv,bb,m,C,vs,H,h);break;
       case 2:kc_solve_64(z.delta.data(),z.a.data(),z.inter.data(),vv,bb,m,C,vs,H,h);break;
       case 3:kc_solve_32(z.delta.data(),z.a.data(),z.inter.data(),vv,bb,m,C,vs,H,h);break;
      }
     }else{
"""+old_solve+"""     }
     KC_TICK(7);
"""
s=change(s,old_solve,new_solve,2)
old_coeff="     // Stable within-chunk coefficients; channel products replace repeated exp calls.\n     for(int i=0;i<m;++i){\n      alignas(64) float decay[D];std::fill(decay,decay+D,1.f);\n      for(int j=i;j>=0;--j){\n       __m512 aq=_mm512_setzero_ps(),ak=_mm512_setzero_ps();\n       for(int d=0;d<D;d+=16){auto ev=_mm512_load_ps(decay+d);if(j<i){ev=_mm512_mul_ps(ev,_mm512_loadu_ps(z.e.data()+(j+1)*D+d));_mm512_store_ps(decay+d,ev);}auto weighted=_mm512_mul_ps(ev,_mm512_loadu_ps(z.k.data()+j*D+d));aq=_mm512_fmadd_ps(_mm512_loadu_ps(z.q.data()+i*D+d),weighted,aq);ak=_mm512_fmadd_ps(_mm512_loadu_ps(z.k.data()+i*D+d),weighted,ak);}\n       z.coeff[i*C+j]=_mm512_reduce_add_ps(aq);if(j<i)z.a[i*C+j]=bet[(start+i)*H+h]*_mm512_reduce_add_ps(ak);\n      }\n     }"
s=change(s,old_coeff,"     if(cache_variant&4)kc_coeff_regs(z.coeff.data(),z.a.data(),z.q.data(),z.k.data(),z.e.data(),bet+int64_t(start)*H,m,C,H,h);else{\n"+old_coeff+"\n     }",2)
old_incoming="     for(int i=0;i<m;++i){\n      if(dense)for(int d=0;d<D;d+=16)at::vec::Vectorized<float>::loadu(z.pfx.data()+i*D+d).exp().store(cumulative+d);\n      for(int d=0;d<D;++d){if(!dense)cumulative[d]*=z.e[i*D+d];z.r[i*D+d]=z.k[i*D+d]*cumulative[d];z.r[(m+i)*D+d]=z.q[i*D+d]*cumulative[d];}\n     }"
s=change(s,old_incoming,"     if(canonical&&(cache_variant&8))kc_incoming_bf16(z.rb.data(),z.q.data(),z.k.data(),z.e.data(),m,cumulative);else{\n"+old_incoming+"\n     }\n     KC_TICK(3);",2)
s=change(s,"      for(int i=0;i<2*m;++i)for(int d=0;d<D;d+=16)_mm256_storeu_si256", "      if(!(cache_variant&8))for(int i=0;i<2*m;++i)for(int d=0;d<D;d+=16)_mm256_storeu_si256",2)
# Observer clocks are compiled out of the measurement library.
marker=" int64_t qs=q.stride(0),qh=q.stride(1),ks=k.stride(0),kh=k.stride(1),vs=v.stride(0),vh=v.stride(1);"
s=change(s,marker,marker+"\n KC_TRACE(N*H);",2)
s=change(s," at::parallel_for(0,N*H,0,[&](int64_t lo,int64_t hi){\n  ScopedFTZ denormal_scope;"," at::parallel_for(0,N*H,0,[&](int64_t lo,int64_t hi){\n  KC_BEGIN();ScopedFTZ denormal_scope;",1)
s=change(s," at::parallel_for(0,P,0,[&](int64_t lo,int64_t hi){\n  ScopedFTZ denormal_scope;"," at::parallel_for(0,P,0,[&](int64_t lo,int64_t hi){\n  KC_BEGIN();ScopedFTZ denormal_scope;",1)
s=change(s,"     int m=std::min(C,cp[n+1]-start);","     int m=std::min(C,cp[n+1]-start);KC_RESET();",2)
s=change(s,"     for(int i=0;i<m;++i){\n      norm_row", "     KC_TICK(1);\n     for(int i=0;i<m;++i){\n      norm_row",2)
s=change(s,"     // Incoming-state rows use inclusive", "     KC_TICK(2);\n     // Incoming-state rows use inclusive",2)
s=change(s,"      at::native::cpublas::brgemm(2*m,D,D,D,D,D,false,z.rb.data(),z.bp.data(),z.inter.data());", "      KC_TICK(4);\n      at::native::cpublas::brgemm(2*m,D,D,D,D,D,false,z.rb.data(),z.bp.data(),z.inter.data());\n      KC_TICK(5);",2)
s=change(s,"     // Current-row residency;", "     KC_TICK(6);\n     // Current-row residency;",2)
s=change(s,"     for(int i=0;i<m;++i)for(int d=0;d<D;++d)op[(int64_t(start+i)*H+h)*D+d]=BF(z.inter[(m+i)*D+d]);", "     KC_TICK(8);\n     for(int i=0;i<m;++i)for(int d=0;d<D;++d)op[(int64_t(start+i)*H+h)*D+d]=BF(z.inter[(m+i)*D+d]);\n     KC_TICK(9);",2)
scale="      for(int value=0;value<D;++value)for(int d=0;d<D;d+=16)_mm512_storeu_ps(state+value*D+d,_mm512_mul_ps(_mm512_loadu_ps(state+value*D+d),_mm512_load_ps(tail+d)));"
s=change(s,scale,"      KC_TICK(10);\n"+scale+"\n      KC_TICK(11);",2)
outmm="      at::native::cpublas::brgemm(D,D,C,C,D,D,true,z.kb.data(),z.bp.data(),state);"
s=change(s,outmm,outmm+"\n      KC_TICK(12);",2)
s=change(s,"TORCH_LIBRARY(kda_flow,m){","""TORCH_LIBRARY(kda_flow,m){
#ifdef KC_PROFILE
 m.def("get_profile() -> Tensor",[](){return kc_last_profile;});
#endif
""",1)
# Rename the registration and C++ namespaces; shared helper names are isolated too.
os.environ["MAX_JOBS"]="1"
import torch
torch.set_num_threads(1)
from torch.utils.cpp_extension import load
flags=["-O3","-std=c++20","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"]
binaries={}
for name,profile in [("kda_cache",False),("kda_cache_profile",True)]:
 cpp=S/(name+".cpp");cpp.write_text(s.replace("kda_flow",name))
 B=R/".cache/torch_extensions"/(name+"_20261111");B.mkdir(parents=True,exist_ok=True)
 load(name=name,sources=[str(cpp)],build_directory=str(B),
      extra_cflags=flags+(["-DKC_PROFILE"] if profile else []),
      extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
 binaries[name]=str((B/(name+".so")).relative_to(R))
 receipt=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),binaries=binaries,compile_flags=flags,original_source_sha256=sha(source),original_binary_sha256=sha(old_binary),
    hashes={str(p.relative_to(R)):sha(p) for p in [Path(__file__),S/"cache_helpers.inc",cpp,B/(name+".so"),B/"build.ninja"]})
 (O/("BUILD_"+name+".json")).write_text(json.dumps(receipt,indent=2)+"\n")
record=dict(complete=True,binaries=binaries,original_source_sha256=sha(source),original_binary_sha256=sha(old_binary),
 hashes={str(p.relative_to(R)):sha(p) for p in [source,old_binary,Path(__file__),S/"cache_helpers.inc",S/"kda_cache.cpp",S/"kda_cache_profile.cpp"]+[R/x for x in binaries.values()]},
 variants={str(x):dict(register_solve={0:0,1:128,2:64,3:32}[x&3],register_coefficients=bool(x&4),direct_BF16_incoming=bool(x&8)) for x in range(16)},
 scope="Isolated current-candidate tuning. Existing candidate and GPU port remain immutable. Profiling is a separate instrumented DSO.")
(O/"BUILD.json").write_text(json.dumps(record,indent=2)+"\n")
print("CACHE BUILD COMPLETE",json.dumps(record),flush=True)
