// Experimental KDA forward cores: BF16 inputs, FP32 recurrent state [slot,H,V,K].
// All gate inputs are activated log decays, beta is activated. No backward.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/native/CPUBlas.h>
#include <ATen/cpu/vec/vec.h>
#include <torch/library.h>
#include <immintrin.h>
#include <cmath>
#include <vector>
using BF=at::BFloat16;
constexpr int D=128;
// Scope denormal handling to this worker invocation, restoring caller MXCSR.
// Terms smaller than FP32 normal range contribute far below the accuracy gate.
struct ScopedFTZ { unsigned previous; ScopedFTZ():previous(_mm_getcsr()){_mm_setcsr(previous|0x8040);} ~ScopedFTZ(){_mm_setcsr(previous);} };
struct Scratch {
 std::vector<float> s,q,k,e,r,coeff,a,inter,delta,kend,pfx;
 std::vector<BF> rb,bp,ab,db,kb;
 Scratch(int C):s(D*D),q(C*D),k(C*D),e(C*D),r(2*C*D),coeff(C*C),a(C*C),inter(2*C*D),delta(C*D),kend(D*C),pfx(C*D),rb(2*C*D),bp(D*D),ab(C*C),db(C*D),kb(D*C){}
};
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
inline void pack_b(BF* dst,const float* src,int K,int N,int ld){
 // Convert 16 output columns and interleave the two K rows into BF16 VNNI.
 for(int k=0;k<K;k+=2)for(int n=0;n<N;n+=16){
  __m256i a=(__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(src+k*ld+n));
  __m256i b=(__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(src+(k+1)*ld+n));
  __m256i lo=_mm256_unpacklo_epi16(a,b),hi=_mm256_unpackhi_epi16(a,b);
  _mm256_storeu_si256((__m256i*)(dst+k*N+2*n),_mm256_permute2x128_si256(lo,hi,0x20));
  _mm256_storeu_si256((__m256i*)(dst+k*N+2*n+16),_mm256_permute2x128_si256(lo,hi,0x31));
 }
}
inline void mm(int M,int N,int K,const float* A,int lda,const float* B,int ldb,float* out,int ldc,bool add,bool amx,BF* ap,BF* bp){
 if(amx){
  for(int m=0;m<M;++m)for(int k=0;k<K;k+=16)_mm256_storeu_si256((__m256i*)(ap+m*K+k),(__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(A+m*lda+k)));
  pack_b(bp,B,K,N,ldb);
  at::native::cpublas::brgemm(M,N,K,K,N,ldc,add,ap,bp,out);
 } else at::native::cpublas::brgemm(M,N,K,lda,ldb,ldc,add,A,B,out,false);
}

namespace kda_mechanism {
at::Tensor update(const at::Tensor& k,const at::Tensor& delta,const at::Tensor& alpha,const at::Tensor& states,const at::Tensor& idx,const at::Tensor& cu,int64_t chunk,int64_t mode){
 TORCH_CHECK(k.device().is_cpu() && delta.device().is_cpu() && alpha.device().is_cpu() && idx.device().is_cpu() && cu.device().is_cpu() && k.scalar_type()==at::kFloat && k.dim()==3 && k.size(2)==D && k.is_contiguous(),"k FP32 [T,H,128]");
 TORCH_CHECK(delta.sizes()==k.sizes() && alpha.sizes()==k.sizes() && delta.scalar_type()==at::kFloat && alpha.scalar_type()==at::kFloat && delta.is_contiguous() && alpha.is_contiguous(),"delta/alpha FP32");
 int64_t T=k.size(0),H=k.size(1),N=idx.numel(),C=chunk;
 TORCH_CHECK(states.device().is_cpu() && states.scalar_type()==at::kFloat && states.dim()==4 && states.size(1)==H && states.size(2)==D && states.size(3)==D && states.is_contiguous(),"state [pool,H,V,K]");
 TORCH_CHECK(idx.dim()==1 && cu.dim()==1 && idx.scalar_type()==at::kInt && cu.scalar_type()==at::kInt && idx.is_contiguous() && cu.is_contiguous() && cu.numel()==N+1,"int32 indices/cu");
 TORCH_CHECK(C==16 || C==32 || C==64,"C16/32/64");TORCH_CHECK(mode>=0 && mode<=5,"mode0..5");auto ip=idx.data_ptr<int32_t>(),cp=cu.data_ptr<int32_t>();
 TORCH_CHECK(cp[0]==0 && cp[N]==T,"sequence bounds");
 for(int n=0;n<N;++n){TORCH_CHECK(ip[n]>=-1 && ip[n]<states.size(0) && cp[n]>=0 && cp[n]<=cp[n+1],"valid slots/bounds");for(int j=0;j<n;++j)TORCH_CHECK(ip[n]<0 || ip[n]!=ip[j],"duplicate state slot");}
 auto kp=k.data_ptr<float>(),dp=delta.data_ptr<float>(),ap=alpha.data_ptr<float>(),sp=states.data_ptr<float>();
 at::parallel_for(0,N*H,0,[&](int64_t lo,int64_t hi){ScopedFTZ scope;Scratch z(C);
  for(int64_t task=lo;task<hi;++task){int n=task/H,h=task%H;if(ip[n]<0)continue;float* state=sp+(int64_t(ip[n])*H+h)*D*D;
   if(mode==3){for(int v=0;v<D;++v)for(int d=0;d<D;++d)z.s[d*D+v]=state[v*D+d];}
   for(int start=cp[n];start<cp[n+1];start+=C){int m=std::min<int64_t>(C,cp[n+1]-start);alignas(64) float decay[D];std::fill(decay,decay+D,1.f);
    std::fill(z.kend.begin(),z.kend.end(),0.f);std::fill(z.delta.begin(),z.delta.end(),0.f);std::fill(z.kb.begin(),z.kb.end(),BF(0));std::fill(z.bp.begin(),z.bp.end(),BF(0));
    for(int j=m-1;j>=0;--j){int64_t off=(int64_t(start+j)*H+h)*D;alignas(64) float weighted[D];
     for(int d=0;d<D;d+=16){auto live=_mm512_load_ps(decay+d);auto w=_mm512_mul_ps(_mm512_loadu_ps(kp+off+d),live);_mm512_store_ps(weighted+d,w);_mm512_store_ps(decay+d,_mm512_mul_ps(live,_mm512_loadu_ps(ap+off+d)));}
     if(mode==0 || mode==4){
      // A[v,j] = delta[j,v]; B packed K rows interleaved for each key column.
      
      if(j%2){for(int d=0;d<D;++d)z.e[d]=weighted[d];}
      else for(int d=0;d<D;d+=16){
       __m256i even=(__m256i)_mm512_cvtneps_pbh(_mm512_load_ps(weighted+d));
       __m256i odd=(__m256i)_mm512_cvtneps_pbh(j+1<m?_mm512_loadu_ps(z.e.data()+d):_mm512_setzero_ps());
       auto lo=_mm256_unpacklo_epi16(even,odd),hi=_mm256_unpackhi_epi16(even,odd);
       _mm256_storeu_si256((__m256i*)(z.bp.data()+j*D+2*d),_mm256_permute2x128_si256(lo,hi,0x20));
       _mm256_storeu_si256((__m256i*)(z.bp.data()+j*D+2*d+16),_mm256_permute2x128_si256(lo,hi,0x31));
      }
     }else if(mode==5){for(int d=0;d<D;++d)z.kend[j*D+d]=weighted[d];}
      else if(mode==3){for(int d=0;d<D;++d){z.kend[d*C+j]=weighted[d];z.delta[j*D+d]=dp[off+d];}}
     else {for(int d=0;d<D;++d){z.kend[j*D+d]=weighted[d];z.delta[d*C+j]=dp[off+d];}}
    }
    if(mode==0 || mode==4 || mode==5){
     alignas(64) int offsets[16];for(int lane=0;lane<16;++lane)offsets[lane]=lane*H*D;
     auto offv=_mm512_load_si512(offsets);
     for(int v=0;v<D;++v)for(int j=0;j<m;j+=16){int count=std::min(16,m-j);__mmask16 mask=(1u<<count)-1;
      auto values=_mm512_mask_i32gather_ps(_mm512_setzero_ps(),mask,offv,dp+(int64_t(start+j)*H+h)*D+v,4);
      _mm256_storeu_si256((__m256i*)(z.kb.data()+v*C+j),(__m256i)_mm512_cvtneps_pbh(values));
     }
    }
    if(mode==3){for(int d=0;d<D;++d)for(int v=0;v<D;++v)z.s[d*D+v]*=decay[d];mm(D,D,C,z.kend.data(),C,z.delta.data(),D,z.s.data(),D,true,true,z.kb.data(),z.bp.data());}
    else {
     for(int v=0;v<D;++v)for(int d=0;d<D;d+=16)_mm512_storeu_ps(state+v*D+d,_mm512_mul_ps(_mm512_loadu_ps(state+v*D+d),_mm512_load_ps(decay+d)));
     if(mode==5){pack_b(z.bp.data(),z.kend.data(),C,D,D);at::native::cpublas::brgemm(D,D,C,C,D,D,true,z.kb.data(),z.bp.data(),state);}
     else if(mode==0 || mode==4)at::native::cpublas::brgemm(D,D,C,C,D,D,true,z.kb.data(),z.bp.data(),state);
     else if(mode==1)at::native::cpublas::brgemm(D,D,C,C,D,D,true,z.delta.data(),z.kend.data(),state,false);
     else for(int v=0;v<D;++v)for(int j=0;j<m;++j)for(int d=0;d<D;d+=16)_mm512_storeu_ps(state+v*D+d,_mm512_fmadd_ps(_mm512_set1_ps(z.delta[v*C+j]),_mm512_loadu_ps(z.kend.data()+j*D+d),_mm512_loadu_ps(state+v*D+d)));
    }
   }
   if(mode==3)for(int v=0;v<D;++v)for(int d=0;d<D;++d)state[v*D+d]=z.s[d*D+v];
   at::native::cpublas::brgemm_release();
  }
 });return states;
}

}
TORCH_LIBRARY(kda_mechanism,m){m.def("update(Tensor k, Tensor delta, Tensor alpha, Tensor(a!) states, Tensor indices, Tensor cu, int chunk, int mode) -> Tensor(a!)");}
TORCH_LIBRARY_IMPL(kda_mechanism,CPU,m){m.impl("update",kda_mechanism::update);}
