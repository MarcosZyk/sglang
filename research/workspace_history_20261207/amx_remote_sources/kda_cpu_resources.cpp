#include <torch/library.h>
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/cpu/vec/vec.h>
#include <immintrin.h>
#include <cmath>
#include <type_traits>
#include <vector>
namespace kda_cpu_resources {
constexpr int D=128;
using BF=at::BFloat16;
struct ScopedFTZ { unsigned old; ScopedFTZ():old(_mm_getcsr()){_mm_setcsr(old|0x8040);} ~ScopedFTZ(){_mm_setcsr(old);} };
inline void norm_row(float* qn,float* kn,float* eg,const BF* q,const BF* k,const float* g){
 float qs=1e-6f,ks=1e-6f;
 for(int d=0;d<D;++d){qn[d]=float(q[d]);kn[d]=float(k[d]);qs+=qn[d]*qn[d];ks+=kn[d]*kn[d];}
 float qscale=1.f/std::sqrt(qs*float(D)),kscale=1.f/std::sqrt(ks);
 for(int d=0;d<D;d+=16){
  auto qv=_mm512_loadu_ps(qn+d),kv=_mm512_loadu_ps(kn+d);
  _mm512_storeu_ps(qn+d,_mm512_mul_ps(qv,_mm512_set1_ps(qscale)));
  _mm512_storeu_ps(kn+d,_mm512_mul_ps(kv,_mm512_set1_ps(kscale)));
  at::vec::Vectorized<float>::loadu(g+d).exp().store(eg+d);
 }
}
// Experimental bridge specialization: create activated log-gates once in the CPU layout.
// Float32/BF16 raw inputs, arbitrary token/head strides, contiguous key channels.
// A_log and bias are float32. lower_bound==0 selects the unbounded softplus gate.
template<class Scalar> inline __m512 next_load16(const Scalar* p){
 if constexpr(std::is_same_v<Scalar,float>)return _mm512_loadu_ps(p);
 else return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)),16));
}
template<class G,class B>
std::tuple<at::Tensor,at::Tensor> next_prepare_typed(const at::Tensor& raw,const at::Tensor& beta,const at::Tensor& Alog,const at::Tensor& bias,double bound,bool raw_beta){
 const int64_t T=raw.size(0),H=raw.size(1);auto options=raw.options().dtype(at::kFloat);
 auto gates=at::empty({T,H,D},options),betas=at::empty({T,H},options);
 auto gp=raw.data_ptr<G>();auto bp=beta.data_ptr<B>();auto ap=Alog.data_ptr<float>();auto dp=bias.numel()?bias.data_ptr<float>():nullptr;
 auto out=gates.data_ptr<float>(),bout=betas.data_ptr<float>();std::vector<float> factors(H);for(int64_t h=0;h<H;++h)factors[h]=std::exp(ap[h]);
 at::parallel_for(0,T*H,256,[&](int64_t lo,int64_t hi){
  for(int64_t row=lo;row<hi;++row){int64_t t=row/H,h=row%H;const G* source=gp+t*raw.stride(0)+h*raw.stride(1);auto factor=_mm512_set1_ps(factors[h]);
   for(int d=0;d<D;d+=16){
    auto x=next_load16(source+d);if(dp)x=_mm512_add_ps(x,_mm512_loadu_ps(dp+h*D+d));
    alignas(64) float temporary[16];
    if(bound<0){
     x=_mm512_mul_ps(factor,x);_mm512_store_ps(temporary,_mm512_sub_ps(_mm512_setzero_ps(),x));
     at::vec::Vectorized<float>::loadu(temporary).exp().store(temporary);
     x=_mm512_mul_ps(_mm512_set1_ps(float(bound)),_mm512_div_ps(_mm512_set1_ps(1.f),_mm512_add_ps(_mm512_set1_ps(1.f),_mm512_load_ps(temporary))));
    }else{
     // Stable softplus, including PyTorch's threshold20 branch.
     auto absolute=_mm512_abs_ps(x);_mm512_store_ps(temporary,_mm512_sub_ps(_mm512_setzero_ps(),absolute));
     at::vec::Vectorized<float>::loadu(temporary).exp().log1p().store(temporary);
     auto soft=_mm512_add_ps(_mm512_max_ps(x,_mm512_setzero_ps()),_mm512_load_ps(temporary));
     soft=_mm512_mask_mov_ps(soft,_mm512_cmp_ps_mask(x,_mm512_set1_ps(20.f),_CMP_GT_OQ),x);
     x=_mm512_sub_ps(_mm512_setzero_ps(),_mm512_mul_ps(factor,soft));
    }
    _mm512_storeu_ps(out+row*D+d,x);
   }
   float value=float(bp[t*beta.stride(0)+h*beta.stride(1)]);
   if(raw_beta){float e=std::exp(-std::abs(value));value=value>=0?1.f/(1.f+e):e/(1.f+e);}
   bout[row]=value;
  }
 });return {gates,betas};
}
std::tuple<at::Tensor,at::Tensor> next_prepare(const at::Tensor& raw,const at::Tensor& beta,const at::Tensor& Alog,const at::Tensor& bias,double bound,bool raw_beta){
 TORCH_CHECK(raw.device().is_cpu()&&beta.device().is_cpu()&&Alog.device().is_cpu()&&bias.device().is_cpu(),"CPU gate bridge");
 TORCH_CHECK(raw.dim()==3&&raw.size(2)==D&&raw.stride(2)==1,"raw_g [T,H,128], contiguous channels");
 TORCH_CHECK(raw.scalar_type()==at::kFloat||raw.scalar_type()==at::kBFloat16,"FP32/BF16 raw gate");
 TORCH_CHECK(beta.dim()==2&&beta.size(0)==raw.size(0)&&beta.size(1)==raw.size(1),"beta [T,H]");
 TORCH_CHECK(beta.scalar_type()==at::kFloat||beta.scalar_type()==at::kBFloat16,"FP32/BF16 beta");
 TORCH_CHECK(Alog.scalar_type()==at::kFloat&&Alog.is_contiguous()&&Alog.numel()==raw.size(1),"FP32 A_log per head");
 TORCH_CHECK(bias.scalar_type()==at::kFloat&&bias.is_contiguous()&&(bias.numel()==0||bias.numel()==raw.size(1)*D),"FP32 channel bias or empty tensor");
 TORCH_CHECK(bound==0||(bound>=-5&&bound<0),"Safe bound[-5,0) or0 for unbounded");
 if(raw.scalar_type()==at::kFloat){
  if(beta.scalar_type()==at::kFloat)return next_prepare_typed<float,float>(raw,beta,Alog,bias,bound,raw_beta);
  return next_prepare_typed<float,BF>(raw,beta,Alog,bias,bound,raw_beta);
 }
 if(beta.scalar_type()==at::kFloat)return next_prepare_typed<BF,float>(raw,beta,Alog,bias,bound,raw_beta);
 return next_prepare_typed<BF,BF>(raw,beta,Alog,bias,bound,raw_beta);
}


std::tuple<at::Tensor,at::Tensor> short_forward(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,const at::Tensor& g,const at::Tensor& beta,const at::Tensor& pool,const at::Tensor& idx,const at::Tensor& cu,int64_t rows){
 TORCH_CHECK(q.device().is_cpu()&&k.device().is_cpu()&&v.device().is_cpu()&&g.device().is_cpu()&&beta.device().is_cpu()&&pool.device().is_cpu()&&idx.device().is_cpu()&&cu.device().is_cpu(),"CPU only");
 TORCH_CHECK(q.dim()==3&&q.size(2)==D&&q.scalar_type()==at::kBFloat16&&q.stride(2)==1,"Q BF16[T,H,128] contiguous channels");
 TORCH_CHECK(k.sizes()==q.sizes()&&v.sizes()==q.sizes()&&k.scalar_type()==at::kBFloat16&&v.scalar_type()==at::kBFloat16&&k.stride(2)==1&&v.stride(2)==1,"matching strided BF16 K/V");
 int64_t T=q.size(0),H=q.size(1),N=idx.numel();
 TORCH_CHECK(g.sizes()==q.sizes()&&g.scalar_type()==at::kFloat&&g.is_contiguous(),"FP32 contiguous activated log gates");
 TORCH_CHECK(beta.dim()==2&&beta.size(0)==T&&beta.size(1)==H&&beta.scalar_type()==at::kFloat&&beta.is_contiguous(),"FP32 beta[T,H]");
 TORCH_CHECK(pool.dim()==4&&pool.size(1)==H&&pool.size(2)==D&&pool.size(3)==D&&pool.scalar_type()==at::kFloat&&pool.is_contiguous(),"FP32 state[pool,H,V,K]");
 TORCH_CHECK(idx.dim()==1&&idx.scalar_type()==at::kInt&&idx.is_contiguous()&&cu.dim()==1&&cu.numel()==N+1&&cu.scalar_type()==at::kInt&&cu.is_contiguous(),"indices/boundaries int32");
 TORCH_CHECK(rows==16||rows==32||rows==64||rows==128,"value rows16/32/64/128");
 auto ip=idx.data_ptr<int32_t>(),cp=cu.data_ptr<int32_t>();TORCH_CHECK(cp[0]==0&&cp[N]==T,"boundaries cover T");
 for(int n=0;n<N;++n){TORCH_CHECK(cp[n]<=cp[n+1]&&cp[n+1]-cp[n]<=16&&ip[n]>=-1&&ip[n]<pool.size(0),"short append/valid state slot");for(int j=0;j<n;++j)TORCH_CHECK(ip[n]<0||ip[n]!=ip[j],"distinct live slots");}
 auto out=at::zeros(q.sizes(),q.options());auto qp=q.data_ptr<BF>(),kp=k.data_ptr<BF>(),vp=v.data_ptr<BF>(),op=out.data_ptr<BF>();auto gp=g.data_ptr<float>(),bp=beta.data_ptr<float>(),sp=pool.data_ptr<float>();
 at::parallel_for(0,N*H,0,[&](int64_t lo,int64_t hi){ScopedFTZ scope;alignas(64) float qn[D],kn[D],eg[D];
  for(int64_t task=lo;task<hi;++task){int n=task/H,h=task%H;if(ip[n]<0)continue;float* state=sp+(int64_t(ip[n])*H+h)*D*D;
   // Value rows are independent. Keep one state block live across all tokens;
   // repeat the shared O(D) normalization in exchange for state locality.
   for(int v0=0;v0<D;v0+=rows)for(int t=cp[n];t<cp[n+1];++t){
    norm_row(qn,kn,eg,qp+t*q.stride(0)+h*q.stride(1),kp+t*k.stride(0)+h*k.stride(1),gp+(int64_t(t)*H+h)*D);
    for(int value=v0;value<v0+rows;++value){
     __m512 live[8];__m512 sum=_mm512_setzero_ps();
     for(int b=0;b<8;++b){live[b]=_mm512_mul_ps(_mm512_loadu_ps(state+value*D+b*16),_mm512_load_ps(eg+b*16));sum=_mm512_fmadd_ps(live[b],_mm512_load_ps(kn+b*16),sum);}
     float delta=(float(vp[t*v.stride(0)+h*v.stride(1)+value])-_mm512_reduce_add_ps(sum))*bp[t*H+h];sum=_mm512_setzero_ps();
     for(int b=0;b<8;++b){live[b]=_mm512_fmadd_ps(_mm512_load_ps(kn+b*16),_mm512_set1_ps(delta),live[b]);_mm512_storeu_ps(state+value*D+b*16,live[b]);sum=_mm512_fmadd_ps(live[b],_mm512_load_ps(qn+b*16),sum);}
     op[(int64_t(t)*H+h)*D+value]=BF(_mm512_reduce_add_ps(sum));
    }
   }
  }
 });return {out,pool};
}
TORCH_LIBRARY(kda_cpu_resources,m){
 m.def("prepare(Tensor raw_g, Tensor beta, Tensor A_log, Tensor dt_bias, float lower_bound, bool beta_is_raw) -> (Tensor, Tensor)");
 m.def("short(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) pool, Tensor idx, Tensor cu, int rows) -> (Tensor, Tensor(a!))");
}
TORCH_LIBRARY_IMPL(kda_cpu_resources,CPU,m){m.impl("prepare",next_prepare);m.impl("short",short_forward);}
}
