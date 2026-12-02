"""Build isolated consume-stage probes. Docker only; no production changes."""
from pathlib import Path
import hashlib,json,os
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
NAME="kda_consume_size_probe_20261202"
BUILD=ROOT/".cache/torch_extensions"/NAME
BUILD.mkdir(parents=True,exist_ok=True)
BASE=ROOT/".cache/torch_extensions/kda_head_reuse_20261202/kda_head_reuse_20261202.cpp"
prefix=BASE.read_text().split("// Experimental C32 intra-head cooperative prefill.")[0]
body=r"""
namespace kda_consume_size_probe {
using Clock=std::chrono::steady_clock;
inline void fence(void* p) { asm volatile("" : : "r"(p) : "memory"); }
double gemm(const at::Tensor& a,const at::Tensor& b,const at::Tensor& out,
            int64_t M,int64_t N,int64_t K,bool add,int64_t repeats) {
  TORCH_CHECK(a.scalar_type()==at::kBFloat16 && b.scalar_type()==at::kBFloat16 &&
              out.scalar_type()==at::kFloat && a.numel()==M*K &&
              b.numel()==K*N && out.numel()==M*N,"GEMM probe operands");
  auto ap=a.data_ptr<BF>();auto bp=b.data_ptr<BF>();auto cp=out.data_ptr<float>();
  for(int i=0;i<40;++i)at::native::cpublas::brgemm(M,N,K,K,N,N,add,ap,bp,cp);
  auto started=Clock::now();
  for(int64_t i=0;i<repeats;++i) {
    at::native::cpublas::brgemm(M,N,K,K,N,N,add,ap,bp,cp);
    fence(cp);
  }
  auto ended=Clock::now();
  at::native::cpublas::brgemm_release();
  return std::chrono::duration<double,std::milli>(ended-started).count()/repeats;
}
template<int CC,int RR,int GROUP>
void solve(float* delta,const float* a,const float* inter,const BF* values,
           const float* beta,int64_t vs,int64_t H) {
  constexpr int lanes=RR/16;
  for(int i=0;i<CC;i+=GROUP) {
    __m512 x[GROUP][lanes];
#pragma GCC unroll 2
    for(int r=0;r<GROUP;++r) {
      auto bb=_mm512_set1_ps(beta[int64_t(i+r)*H]);
#pragma GCC unroll 8
      for(int p=0;p<lanes;++p)
        x[r][p]=_mm512_mul_ps(bb,_mm512_sub_ps(
          kc_load_bf16(values+int64_t(i+r)*vs+p*16),
          _mm512_loadu_ps(inter+int64_t(i+r)*RR+p*16)));
    }
    // Previous completed rows are available to both current rows.
    // Each row retains ascending j order; row i+1 finishes after row i.
    for(int j=0;j<i;++j) {
#pragma GCC unroll 2
      for(int r=0;r<GROUP;++r) {
        auto c=_mm512_set1_ps(a[(i+r)*CC+j]);
#pragma GCC unroll 8
        for(int p=0;p<lanes;++p)
          x[r][p]=_mm512_fnmadd_ps(c,
             _mm512_loadu_ps(delta+int64_t(j)*RR+p*16),x[r][p]);
      }
    }
#pragma GCC unroll 2
    for(int r=0;r<GROUP;++r) {
      for(int j=i;j<i+r;++j) {
        auto c=_mm512_set1_ps(a[(i+r)*CC+j]);
#pragma GCC unroll 8
        for(int p=0;p<lanes;++p)
          x[r][p]=_mm512_fnmadd_ps(c,
             _mm512_loadu_ps(delta+int64_t(j)*RR+p*16),x[r][p]);
      }
#pragma GCC unroll 8
      for(int p=0;p<lanes;++p)
        _mm512_storeu_ps(delta+int64_t(i+r)*RR+p*16,x[r][p]);
    }
  }
}
using SolveFn=void(*)(float*,const float*,const float*,const BF*,const float*,int64_t,int64_t);
template<int CC,int RR> SolveFn group_fn(int group) {
  return group==1?solve<CC,RR,1>:solve<CC,RR,2>;
}
template<int CC> SolveFn row_fn(int RR,int group) {
  if(RR==32)return group_fn<CC,32>(group);
  if(RR==64)return group_fn<CC,64>(group);
  return group_fn<CC,128>(group);
}
SolveFn choose(int CC,int RR,int group) {
  if(CC==16)return row_fn<16>(RR,group);
  if(CC==32)return row_fn<32>(RR,group);
  if(CC==64)return row_fn<64>(RR,group);
  if(CC==128)return row_fn<128>(RR,group);
  return row_fn<256>(RR,group);
}
double triangular(const at::Tensor& a,const at::Tensor& inter,const at::Tensor& values,
                  const at::Tensor& beta,const at::Tensor& delta,
                  int64_t CC,int64_t RR,int64_t H,int64_t group,int64_t repeats) {
  TORCH_CHECK((CC==16||CC==32||CC==64||CC==128||CC==256) &&
              (RR==32||RR==64||RR==128) && (group==1||group==2),"solve shape");
  auto fn=choose(CC,RR,group);
  auto d=delta.data_ptr<float>();auto ap=a.data_ptr<float>();
  auto ip=inter.data_ptr<float>();auto vp=values.data_ptr<BF>();auto bp=beta.data_ptr<float>();
  for(int i=0;i<10;++i)fn(d,ap,ip,vp,bp,H*128,H);
  auto started=Clock::now();
  for(int64_t i=0;i<repeats;++i) { fn(d,ap,ip,vp,bp,H*128,H);fence(d); }
  auto ended=Clock::now();
  return std::chrono::duration<double,std::milli>(ended-started).count()/repeats;
}
double transform(const at::Tensor& input,const at::Tensor& output,const at::Tensor& tail,
                 int64_t CC,int64_t RR,int64_t mode,int64_t H,int64_t repeats) {
  auto fp=input.data_ptr<float>();
  auto call=[&]() {
    if(mode==0) kda_cache_vecnorm_prefill::pack_state_rows(output.data_ptr<BF>(),fp,RR);
    else if(mode==1) pack_b(output.data_ptr<BF>(),fp,CC,RR,RR);
    else if(mode==2) blocked_delta(output.data_ptr<BF>(),fp,CC,RR,CC,RR);
    else if(mode==3) {
      auto t=tail.data_ptr<float>();
      for(int r=0;r<RR;++r)for(int d=0;d<128;d+=16)
        _mm512_storeu_ps(fp+int64_t(r)*128+d,
          _mm512_mul_ps(_mm512_loadu_ps(fp+int64_t(r)*128+d),_mm512_loadu_ps(t+d)));
    } else {
      auto out=output.data_ptr<BF>();
      for(int r=0;r<CC;++r)for(int d=0;d<RR;d+=16)
        _mm256_storeu_si256((__m256i*)(out+int64_t(r)*H*128+d),
          (__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(fp+int64_t(r)*RR+d)));
    }
    fence(fp);fence(output.data_ptr());
  };
  for(int i=0;i<20;++i)call();
  auto started=Clock::now();
  for(int64_t i=0;i<repeats;++i)call();
  auto ended=Clock::now();
  return std::chrono::duration<double,std::milli>(ended-started).count()/repeats;
}
}
TORCH_LIBRARY(kda_consume_size_probe,m) {
 m.def("gemm(Tensor a, Tensor b, Tensor(c!) out, int M, int N, int K, bool add, int repeats) -> float");
 m.def("triangular(Tensor a, Tensor inter, Tensor values, Tensor beta, Tensor(d!) delta, int C, int R, int H, int group, int repeats) -> float");
 m.def("transform(Tensor(a!) input, Tensor(b!) output, Tensor tail, int C, int R, int mode, int H, int repeats) -> float");
}
TORCH_LIBRARY_IMPL(kda_consume_size_probe,CPU,m) {
 m.impl("gemm",kda_consume_size_probe::gemm);
 m.impl("triangular",kda_consume_size_probe::triangular);
 m.impl("transform",kda_consume_size_probe::transform);
}
"""
source=BUILD/(NAME+".cpp");source.write_text(prefix+body)
# Frozen helpers implement the production state transpose and delta transforms.
helper=BASE.parent/"cache_helpers.inc"
(BUILD/"cache_helpers.inc").write_bytes(helper.read_bytes())
os.environ["MAX_JOBS"]="4"
from torch.utils.cpp_extension import load
flags=["-O3","-std=c++20","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"]
binary=load(name=NAME,sources=[str(source)],build_directory=str(BUILD),
 extra_include_paths=[str(BUILD)],extra_cflags=flags,extra_ldflags=["-fopenmp"],
 is_python_module=False,verbose=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
receipt={"source_sha256":sha(source),"binary_sha256":sha(binary),"helper_sha256":sha(helper),
 "base_sha256":sha(BASE),"builder_sha256":sha(__file__),"flags":flags,
 "scope":"isolated warm consume primitives; allocation excluded; no serving benefit claim"}
(BUILD/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("CONSUME_PROBE_BUILT",json.dumps(receipt),flush=True)
