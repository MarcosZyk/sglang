#include <omp.h>
#include <sched.h>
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
 Scratch(int C,bool short_only=false,bool canonical_only=false,bool direct_incoming=false):s(short_only||canonical_only?0:D*D),q(short_only?D:C*D),k(short_only?D:C*D),e(short_only?D:C*D),r(short_only?0:canonical_only&&direct_incoming?0:2*C*D),coeff(short_only?0:C*C),a(short_only?0:C*C),inter(short_only?0:2*C*D),delta(short_only?0:C*D),kend(short_only?0:canonical_only?D:D*C),pfx(short_only||canonical_only?0:C*D),rb(short_only?0:2*C*D),bp(short_only?0:D*D),ab(short_only?0:C*C),db(short_only?0:C*D),kb(short_only?0:D*C){}
};

inline void norm_row_vecnorm(float* qn,float* kn,float* eg,const BF* q,const BF* k,const float* g){
 __m512 qsum=_mm512_setzero_ps(),ksum=_mm512_setzero_ps();
 for(int d=0;d<D;d+=16){
  __m256i qb=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q+d));
  __m256i kb=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k+d));
  __m512 qv=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(qb),16));
  __m512 kv=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(kb),16));
  _mm512_storeu_ps(qn+d,qv);_mm512_storeu_ps(kn+d,kv);
  qsum=_mm512_add_ps(qsum,_mm512_mul_ps(qv,qv));
  ksum=_mm512_add_ps(ksum,_mm512_mul_ps(kv,kv));
 }
 float qs=1e-6f+_mm512_reduce_add_ps(qsum);
 float ks=1e-6f+_mm512_reduce_add_ps(ksum);
 float qscale=1.f/std::sqrt(qs*float(D)),kscale=1.f/std::sqrt(ks);
 __m512 qmul=_mm512_set1_ps(qscale),kmul=_mm512_set1_ps(kscale);
 for(int d=0;d<D;d+=16){
  _mm512_storeu_ps(qn+d,_mm512_mul_ps(_mm512_loadu_ps(qn+d),qmul));
  _mm512_storeu_ps(kn+d,_mm512_mul_ps(_mm512_loadu_ps(kn+d),kmul));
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
#include "cache_helpers.inc"
// Independent CPU baseline from FareedKhan-dev/kimi-k3-in-c, revision
// 81bb6c23ccee2154bc35cad922588ab66494a9a9 src/core/k3_ops.c (Apache-2.0; see LICENSE and NOTICE).
// Function body preserved. dk=dv=128, so its larger-dimension heap branch is unused.
#define K3_KDA_STEP_DV 256
inline void k3_fatal_oom(const char*,size_t){std::abort();}
void k3_kda_step(float *S, float *o, const float *q, const float *k,
                 const float *v, const float *alpha, float beta, int dk, int dv)
{
    /* 1. channel-wise decay: scale ROW i of S by alpha[i]. The gate is per key
     *    channel, not a scalar, which is what "channel-wise forget gate" means. */
    for (int i = 0; i < dk; i++) {
        float *row = S + (size_t)i * dv;
        const float a = alpha[i];
        for (int j = 0; j < dv; j++) row[j] *= a;
    }

    /* 2. read the state along k:  u = S^T k */
    /* Allocated AFTER the decay above has already modified S. Returning early here
     * would leave the recurrent state permanently scaled but never updated -- silent,
     * unrecoverable corruption of every subsequent token.
     *
     * AUTOMATIC STORAGE at the sizes that occur. This is the innermost call in the
     * engine: once per head per token per KDA layer, which at K3 scale is 96 x 69 =
     * 6,624 calls per token, and k3_kda_layer runs them from an OpenMP loop, so a heap
     * temporary here is 6,624 malloc/free pairs per token with sixteen threads
     * contending for the allocator. dv is 128 for K3, so the array below covers it and
     * the heap path is dead code in practice. */
    float  ubuf[K3_KDA_STEP_DV];
    float *uheap = NULL;
    float *u = ubuf;
    if (dv > K3_KDA_STEP_DV) {
        uheap = (float *)calloc((size_t)dv, sizeof(float));
        if (!uheap) k3_fatal_oom("KDA recurrence temporary", (size_t)dv * sizeof(float));
        u = uheap;
    } else {
        for (int j = 0; j < dv; j++) u[j] = 0.0f;   /* calloc's zeroing, explicitly */
    }
    for (int i = 0; i < dk; i++) {
        const float ki = k[i];
        if (ki == 0.0f) continue;
        const float *row = S + (size_t)i * dv;
        for (int j = 0; j < dv; j++) u[j] += ki * row[j];
    }

    /* 3. rank-one delta write. (v - u) is the prediction error: this is what makes
     *    it a DELTA rule rather than plain accumulation. */
    for (int i = 0; i < dk; i++) {
        const float ki = k[i];
        if (ki == 0.0f) continue;
        float *row = S + (size_t)i * dv;
        for (int j = 0; j < dv; j++) row[j] += ki * beta * (v[j] - u[j]);
    }

    /* 4. output from the ALREADY UPDATED state: o = S^T q */
    for (int j = 0; j < dv; j++) o[j] = 0.0f;
    for (int i = 0; i < dk; i++) {
        const float qi = q[i];
        if (qi == 0.0f) continue;
        const float *row = S + (size_t)i * dv;
        for (int j = 0; j < dv; j++) o[j] += qi * row[j];
    }
    free(uheap);                                  /* free(NULL) is a no-op */
}

// Model-guided alternatives; included by the isolated builder, never by the primary binary.
#include <memory>
#include <numeric>

// 16x16 register transpose. Four-row groups first transpose within 128-bit lanes,
// then 128-bit lane shuffles concatenate groups into complete columns.
inline void transpose16(__m512* x, __m512* y) {
 __m512 t[4][4];
 for(int g=0;g<4;++g){
  auto a=_mm512_unpacklo_ps(x[4*g],x[4*g+1]);
  auto b=_mm512_unpackhi_ps(x[4*g],x[4*g+1]);
  auto c=_mm512_unpacklo_ps(x[4*g+2],x[4*g+3]);
  auto d=_mm512_unpackhi_ps(x[4*g+2],x[4*g+3]);
  t[g][0]=_mm512_shuffle_ps(a,c,0x44);t[g][1]=_mm512_shuffle_ps(a,c,0xee);
  t[g][2]=_mm512_shuffle_ps(b,d,0x44);t[g][3]=_mm512_shuffle_ps(b,d,0xee);
 }
 for(int c=0;c<4;++c){
  auto a=_mm512_shuffle_f32x4(t[0][c],t[1][c],0x44);
  auto b=_mm512_shuffle_f32x4(t[2][c],t[3][c],0x44);
  auto d=_mm512_shuffle_f32x4(t[0][c],t[1][c],0xee);
  auto e=_mm512_shuffle_f32x4(t[2][c],t[3][c],0xee);
  y[c]=_mm512_shuffle_f32x4(a,b,0x88);y[c+4]=_mm512_shuffle_f32x4(a,b,0xdd);
  y[c+8]=_mm512_shuffle_f32x4(d,e,0x88);y[c+12]=_mm512_shuffle_f32x4(d,e,0xdd);
 }
}
inline void store_pair(BF* dst,__m512 even,__m512 odd){
 auto a=(__m256i)_mm512_cvtneps_pbh(even),b=(__m256i)_mm512_cvtneps_pbh(odd);
 auto lo=_mm256_unpacklo_epi16(a,b),hi=_mm256_unpackhi_epi16(a,b);
 _mm256_storeu_si256((__m256i*)dst,_mm256_permute2x128_si256(lo,hi,0x20));
 _mm256_storeu_si256((__m256i*)(dst+16),_mm256_permute2x128_si256(lo,hi,0x31));
}
inline void blocked_delta(BF* dst,const float* src,int m,int rows,int C,int64_t stride){
 for(int j=0;j<C;j+=16)for(int v=0;v<rows;v+=16){
  __m512 x[16],y[16];
  for(int a=0;a<16;++a)x[a]=j+a<m?_mm512_loadu_ps(src+int64_t(j+a)*stride+v):_mm512_setzero_ps();
  transpose16(x,y);
  for(int a=0;a<16;++a)_mm256_storeu_si256((__m256i*)(dst+(v+a)*C+j),(__m256i)_mm512_cvtneps_pbh(y[a]));
 }
}
inline void blocked_state(BF* dst,const float* state){
 for(int v=0;v<D;v+=16)for(int k=0;k<D;k+=16){
  __m512 x[16],y[16];for(int a=0;a<16;++a)x[a]=_mm512_loadu_ps(state+(v+a)*D+k);
  transpose16(x,y);for(int a=0;a<16;a+=2)store_pair(dst+(k+a)*D+2*v,y[a],y[a+1]);
 }
}
inline void paired_weight(BF* dst,const float* k,const float* alpha,int m,int64_t stride,float* tail){
 for(int j=(m-1)&~1;j>=0;j-=2)for(int d=0;d<D;d+=16){
  auto live=_mm512_load_ps(tail+d),odd=_mm512_setzero_ps();
  if(j+1<m){odd=_mm512_mul_ps(_mm512_loadu_ps(k+int64_t(j+1)*stride+d),live);live=_mm512_mul_ps(live,_mm512_loadu_ps(alpha+int64_t(j+1)*stride+d));}
  auto even=_mm512_mul_ps(_mm512_loadu_ps(k+int64_t(j)*stride+d),live);
  live=_mm512_mul_ps(live,_mm512_loadu_ps(alpha+int64_t(j)*stride+d));_mm512_store_ps(tail+d,live);
  store_pair(dst+j*D+2*d,even,odd);
 }
}
struct OutWork {
 std::unique_ptr<Scratch> common;std::vector<BF> a,b;std::vector<float> w,delta,odd;
 BF *aa,*bb;float *ww,*dd,*oo;
 OutWork(int C,int rows,int flags){
  if(flags&16){a.resize(rows*C);b.resize(C*D);if(flags&1)w.resize(C*D);if(flags&2)delta.resize(C*rows);odd.resize(D);aa=a.data();bb=b.data();ww=w.data();dd=delta.data();oo=odd.data();}
  else{common=std::make_unique<Scratch>(C);aa=common->kb.data();bb=common->bp.data();ww=common->kend.data();dd=common->delta.data();oo=common->e.data();}
 }
 void clear(int C,int rows,int flags,int m){
  if(common){std::fill(common->kend.begin(),common->kend.end(),0.f);std::fill(common->delta.begin(),common->delta.end(),0.f);std::fill(common->kb.begin(),common->kb.end(),BF(0));std::fill(common->bp.begin(),common->bp.end(),BF(0));}
  else{if(m<C){std::fill(aa,aa+rows*C,BF(0));std::fill(bb,bb+C*D,BF(0));}if(flags&1)std::fill(ww,ww+C*D,0.f);if(flags&2)std::fill(dd,dd+C*rows,0.f);}
 }
};
at::Tensor tuned_update(const at::Tensor& k,const at::Tensor& delta,const at::Tensor& alpha,const at::Tensor& states,const at::Tensor& idx,const at::Tensor& cu,int64_t chunk,int64_t flags,int64_t rows,int64_t schedule){
 TORCH_CHECK(k.device().is_cpu() && delta.device().is_cpu() && alpha.device().is_cpu() && states.device().is_cpu() && idx.device().is_cpu() && cu.device().is_cpu(),"CPU tensors required");
 TORCH_CHECK(k.scalar_type()==at::kFloat && k.dim()==3 && k.size(2)==D && k.is_contiguous(),"FP32 k[T,H,128]");
 TORCH_CHECK(delta.sizes()==k.sizes() && alpha.sizes()==k.sizes() && delta.scalar_type()==at::kFloat && alpha.scalar_type()==at::kFloat && delta.is_contiguous() && alpha.is_contiguous(),"delta/alpha FP32 contiguous");
 int64_t T=k.size(0),H=k.size(1),N=idx.numel(),C=chunk;
 TORCH_CHECK(states.scalar_type()==at::kFloat && states.dim()==4 && states.size(1)==H && states.size(2)==D && states.size(3)==D && states.is_contiguous(),"state[pool,H,V,K]");
 TORCH_CHECK(idx.dim()==1 && cu.dim()==1 && idx.scalar_type()==at::kInt && cu.scalar_type()==at::kInt && idx.is_contiguous() && cu.is_contiguous() && cu.numel()==N+1,"int32 index/cu");
 TORCH_CHECK(C==16 || C==32 || C==64 || C==128,"C16/32/64/128");TORCH_CHECK(rows==16 || rows==32 || rows==64 || rows==128,"value rows16/32/64/128");TORCH_CHECK(flags>=0 && flags<32 && schedule>=0 && schedule<=2,"flags0..31, schedule0..2");
 TORCH_CHECK(!(flags&8) || !(flags&1),"paired scan and W materialization are mutually exclusive");
 auto ip=idx.data_ptr<int32_t>(),cp=cu.data_ptr<int32_t>();TORCH_CHECK(cp[0]==0 && cp[N]==T,"cu covers tokens");
 for(int n=0;n<N;++n){TORCH_CHECK(ip[n]>=-1 && ip[n]<states.size(0) && cp[n]>=0 && cp[n]<=cp[n+1],"valid slots/bounds");for(int j=0;j<n;++j)TORCH_CHECK(ip[n]<0 || ip[n]!=ip[j],"duplicate live slot");}
 auto kp=k.data_ptr<float>(),dp=delta.data_ptr<float>(),ap=alpha.data_ptr<float>(),sp=states.data_ptr<float>();
 const int R=D/rows;int64_t J=N*H*R;int P=at::get_num_threads();std::vector<std::vector<int64_t>> lists;
 if(schedule){lists.resize(P);if(schedule==1){for(int64_t j=0;j<J;++j)lists[j%P].push_back(j);}else{
  std::vector<int64_t> order(J);std::iota(order.begin(),order.end(),0);
  std::stable_sort(order.begin(),order.end(),[&](int64_t a,int64_t b){int na=a/(H*R),nb=b/(H*R);return cp[na+1]-cp[na]>cp[nb+1]-cp[nb];});
  std::vector<int64_t> load(P,0);for(auto j:order){int w=std::min_element(load.begin(),load.end())-load.begin();lists[w].push_back(j);int n=j/(H*R);load[w]+=cp[n+1]-cp[n];}
 }}
 auto execute=[&](int64_t task,OutWork& z){
  int n=task/(H*R),h=(task/R)%H,v0=(task%R)*rows;if(ip[n]<0)return;
  float* state=sp+(int64_t(ip[n])*H+h)*D*D+v0*D;
  for(int start=cp[n];start<cp[n+1];start+=C){int m=std::min<int64_t>(C,cp[n+1]-start);z.clear(C,rows,flags,m);alignas(64) float tail[D];std::fill(tail,tail+D,1.f);
   const float* keys=kp+(int64_t(start)*H+h)*D;const float* gates=ap+(int64_t(start)*H+h)*D;int64_t stride=H*D;
   if(flags&8)paired_weight(z.bb,keys,gates,m,stride,tail);
   else{
    for(int j=m-1;j>=0;--j){alignas(64) float weighted[D];
     for(int d=0;d<D;d+=16){auto live=_mm512_load_ps(tail+d);_mm512_store_ps(weighted+d,_mm512_mul_ps(_mm512_loadu_ps(keys+int64_t(j)*stride+d),live));_mm512_store_ps(tail+d,_mm512_mul_ps(live,_mm512_loadu_ps(gates+int64_t(j)*stride+d)));}
     if(flags&1)std::copy(weighted,weighted+D,z.ww+j*D);
     else if(j%2)std::copy(weighted,weighted+D,z.oo);
     else for(int d=0;d<D;d+=16)store_pair(z.bb+j*D+2*d,_mm512_load_ps(weighted+d),j+1<m?_mm512_loadu_ps(z.oo+d):_mm512_setzero_ps());
    }
    if(flags&1)pack_b(z.bb,z.ww,C,D,D);
   }
   const float* deltas=dp+(int64_t(start)*H+h)*D+v0;int64_t ds=H*D;
   if(flags&2){for(int j=0;j<m;++j)std::copy(deltas+int64_t(j)*ds,deltas+int64_t(j)*ds+rows,z.dd+j*rows);deltas=z.dd;ds=rows;}
   if(flags&4)blocked_delta(z.aa,deltas,m,rows,C,ds);
   else{alignas(64) int offsets[16];for(int a=0;a<16;++a)offsets[a]=a*ds;auto off=_mm512_load_si512(offsets);
    for(int v=0;v<rows;++v)for(int j=0;j<m;j+=16){int count=std::min(16,m-j);__mmask16 mask=(1u<<count)-1;auto vals=_mm512_mask_i32gather_ps(_mm512_setzero_ps(),mask,off,deltas+int64_t(j)*ds+v,4);_mm256_storeu_si256((__m256i*)(z.aa+v*C+j),(__m256i)_mm512_cvtneps_pbh(vals));}
   }
   for(int v=0;v<rows;++v)for(int d=0;d<D;d+=16)_mm512_storeu_ps(state+v*D+d,_mm512_mul_ps(_mm512_loadu_ps(state+v*D+d),_mm512_load_ps(tail+d)));
   at::native::cpublas::brgemm(rows,D,C,C,D,D,true,z.aa,z.bb,state);
  }
 };
 at::parallel_for(0,schedule?P:J,0,[&](int64_t lo,int64_t hi){ScopedFTZ scope;OutWork z(C,rows,flags);
  for(int64_t x=lo;x<hi;++x){if(schedule){for(auto j:lists[x])execute(j,z);}else execute(x,z);}
  at::native::cpublas::brgemm_release();
 });return states;
}

namespace kda_cache_vecnorm_reference {

thread_local int flow_output_mode=0; // 0=zeros,1=empty,2=page-prefault
struct OutputScope {int old;OutputScope(int mode):old(flow_output_mode){flow_output_mode=mode;}~OutputScope(){flow_output_mode=old;}};
inline at::Tensor flow_empty_output(const at::Tensor& q,const at::Tensor& indices,const at::Tensor& cu) {
 if(flow_output_mode==0)return at::zeros(q.sizes(),q.options());
 auto output=at::empty(q.sizes(),q.options());auto op=output.data_ptr<BF>();
 if(flow_output_mode==2){int64_t pages=(output.numel()+2047)/2048;
  at::parallel_for(0,pages,0,[&](int64_t lo,int64_t hi){for(int64_t page=lo;page<hi;++page)op[page*2048]=BF(0);});
 }
 auto ip=indices.data_ptr<int32_t>(),cp=cu.data_ptr<int32_t>();int64_t H=q.size(1);
 for(int64_t n=0;n<indices.numel();++n)if(ip[n]<0)
  std::fill(op+int64_t(cp[n])*H*D,op+int64_t(cp[n+1])*H*D,BF(0));
 return output;
}

using Result=std::tuple<at::Tensor,at::Tensor>;
Result run(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,const at::Tensor& g,const at::Tensor& beta,const at::Tensor& states,const at::Tensor& indices,const at::Tensor& cu,int64_t chunk,int64_t mode,int64_t tune){
 TORCH_CHECK(q.device().is_cpu() && k.device().is_cpu() && v.device().is_cpu() && g.device().is_cpu() && beta.device().is_cpu() && states.device().is_cpu() && indices.device().is_cpu() && cu.device().is_cpu() && q.scalar_type()==at::kBFloat16 && q.dim()==3 && q.size(2)==D && q.stride(2)==1,"q: CPU BF16 [T,H,128]");
 TORCH_CHECK(k.sizes()==q.sizes() && v.sizes()==q.sizes() && k.scalar_type()==at::kBFloat16 && v.scalar_type()==at::kBFloat16 && k.stride(2)==1 && v.stride(2)==1,"k/v shapes/dtypes");
 TORCH_CHECK(g.sizes()==q.sizes() && g.scalar_type()==at::kFloat && g.is_contiguous(),"g: contiguous float32 [T,H,128]");
 int64_t T=q.size(0),H=q.size(1),N=indices.numel(),pool=states.size(0);
 TORCH_CHECK(beta.dim()==2 && beta.size(0)==T && beta.size(1)==H && beta.scalar_type()==at::kFloat && beta.is_contiguous(),"beta: float32 [T,H]");
 TORCH_CHECK(states.dim()==4 && states.size(1)==H && states.size(2)==D && states.size(3)==D && states.scalar_type()==at::kFloat && states.is_contiguous(),"states: contiguous float32 [pool,H,V,K]");
 TORCH_CHECK(indices.dim()==1 && cu.dim()==1 && indices.scalar_type()==at::kInt && indices.is_contiguous() && cu.scalar_type()==at::kInt && cu.is_contiguous() && cu.numel()==N+1,"index/cu: int32");
 TORCH_CHECK(chunk==16 || chunk==32 || chunk==64 || chunk==128,"chunk16/32/64/128");TORCH_CHECK(mode>=0 && mode<=8,"mode0/1 vector coefficients BF16/FP32;2/3 recurrent;4/5 dense coefficients BF16/FP32");
 auto ip=indices.data_ptr<int32_t>(),cp=cu.data_ptr<int32_t>();
 TORCH_CHECK(cp[0]==0 && cp[N]==T,"cu covers T");
 for(int n=0;n<N;++n){TORCH_CHECK(ip[n]>=-1 && ip[n]<pool && cp[n]<=cp[n+1],"valid slots/cu");for(int j=0;j<n;++j)TORCH_CHECK(ip[n]<0 || ip[n]!=ip[j],"slots must be independent");}
 TORCH_CHECK(tune>=0 && tune<512,"low five tuning bits plus cache variant0..15");int cache_variant=int(tune>>5);tune&=31;
 auto output=flow_empty_output(q,indices,cu);auto final=states;
 auto qp=q.data_ptr<BF>(),kp=k.data_ptr<BF>(),vp=v.data_ptr<BF>(),op=output.data_ptr<BF>();auto gp=g.data_ptr<float>(),bet=beta.data_ptr<float>(),sp=final.data_ptr<float>();
 int64_t qs=q.stride(0),qh=q.stride(1),ks=k.stride(0),kh=k.stride(1),vs=v.stride(0),vh=v.stride(1);
 KC_TRACE(N*H);
 at::parallel_for(0,N*H,0,[&](int64_t lo,int64_t hi){
  KC_BEGIN();ScopedFTZ denormal_scope;
  bool short_only=mode==2,canonical_only=mode==8;
  if(mode==7){short_only=true;canonical_only=true;for(int64_t task=lo;task<hi;++task){int n=task/H;if(ip[n]<0)continue;int length=cp[n+1]-cp[n];short_only=short_only&&length<=16;canonical_only=canonical_only&&length>16;}}
  Scratch z(chunk,(tune&8)&&short_only,(tune&8)&&canonical_only,(cache_variant&8)&&canonical_only);KC_TICK(0);
  for(int64_t task=lo;task<hi;++task){
   int n=task/H,h=task%H;if(ip[n]<0)continue;int selected=(mode==7 ? (cp[n+1]-cp[n]<=16?2:8):mode);float* state=sp+(int64_t(ip[n])*H+h)*D*D;
   if(selected==2){
    for(int t=cp[n];t<cp[n+1];++t){
     norm_row_vecnorm(z.q.data(),z.k.data(),z.e.data(),qp+t*qs+h*qh,kp+t*ks+h*kh,gp+(int64_t(t)*H+h)*D);
     for(int value=0;value<D;++value){
      __m512 live[8];__m512 sum=_mm512_setzero_ps();
      for(int b=0;b<8;++b){live[b]=_mm512_mul_ps(_mm512_loadu_ps(state+value*D+b*16),_mm512_loadu_ps(z.e.data()+b*16));sum=_mm512_fmadd_ps(live[b],_mm512_loadu_ps(z.k.data()+b*16),sum);}
      float delta=(float(vp[t*vs+h*vh+value])-_mm512_reduce_add_ps(sum))*bet[t*H+h];sum=_mm512_setzero_ps();
      for(int b=0;b<8;++b){live[b]=_mm512_fmadd_ps(_mm512_loadu_ps(z.k.data()+b*16),_mm512_set1_ps(delta),live[b]);_mm512_storeu_ps(state+value*D+b*16,live[b]);sum=_mm512_fmadd_ps(live[b],_mm512_loadu_ps(z.q.data()+b*16),sum);}
      op[(int64_t(t)*H+h)*D+value]=BF(_mm512_reduce_add_ps(sum));
     }
    }
    continue;
   }
   if(selected!=8)for(int key=0;key<D;++key)for(int value=0;value<D;++value)z.s[key*D+value]=state[value*D+key];
   if(selected==6){
    for(int t=cp[n];t<cp[n+1];++t){
     norm_row_vecnorm(z.q.data(),z.k.data(),z.e.data(),qp+t*qs+h*qh,kp+t*ks+h*kh,gp+(int64_t(t)*H+h)*D);
     for(int d=0;d<D;++d)z.delta[d]=float(vp[t*vs+h*vh+d]);
     k3_kda_step(z.s.data(),z.inter.data(),z.q.data(),z.k.data(),z.delta.data(),z.e.data(),bet[t*H+h],D,D);
     for(int d=0;d<D;++d)op[(int64_t(t)*H+h)*D+d]=BF(z.inter[d]);
    }
    for(int v=0;v<D;++v)for(int d=0;d<D;++d)state[v*D+d]=z.s[d*D+v];
    continue;
   }
   if(selected==3){
    for(int t=cp[n];t<cp[n+1];++t){
     norm_row_vecnorm(z.q.data(),z.k.data(),z.e.data(),qp+t*qs+h*qh,kp+t*ks+h*kh,gp+(int64_t(t)*H+h)*D);
     for(int value=0;value<D;value+=16){
      __m512 pred=_mm512_setzero_ps();
      for(int key=0;key<D;++key)pred=_mm512_fmadd_ps(_mm512_loadu_ps(z.s.data()+key*D+value),_mm512_set1_ps(z.k[key]*z.e[key]),pred);
      alignas(64) float val[16];for(int a=0;a<16;++a)val[a]=float(vp[t*vs+h*vh+value+a]);
      __m512 delta=_mm512_mul_ps(_mm512_sub_ps(_mm512_load_ps(val),pred),_mm512_set1_ps(bet[t*H+h])),outv=_mm512_setzero_ps();
      for(int key=0;key<D;++key){auto s=_mm512_fmadd_ps(_mm512_set1_ps(z.k[key]),delta,_mm512_mul_ps(_mm512_loadu_ps(z.s.data()+key*D+value),_mm512_set1_ps(z.e[key])));_mm512_storeu_ps(z.s.data()+key*D+value,s);outv=_mm512_fmadd_ps(s,_mm512_set1_ps(z.q[key]),outv);}
      _mm512_store_ps(val,outv);for(int a=0;a<16;++a)op[(int64_t(t)*H+h)*D+value+a]=BF(val[a]);
     }
    }
   }else{
    bool canonical=selected==8;bool amx=selected==0 || selected==4 || canonical;bool dense=selected==4 || selected==5;int C=chunk;
    for(int start=cp[n];start<cp[n+1];start+=C){
     int m=std::min(C,cp[n+1]-start);KC_RESET();
     std::fill(z.coeff.begin(),z.coeff.end(),0.f);
     if((tune&16)&&canonical){std::fill(z.delta.begin()+m*D,z.delta.end(),0.f);}
     else{std::fill(z.delta.begin(),z.delta.end(),0.f);std::fill(z.a.begin(),z.a.end(),0.f);std::fill(z.kend.begin(),z.kend.end(),0.f);}
     KC_TICK(1);
     for(int i=0;i<m;++i){
      norm_row_vecnorm(z.q.data()+i*D,z.k.data()+i*D,z.e.data()+i*D,qp+(start+i)*qs+h*qh,kp+(start+i)*ks+h*kh,gp+(int64_t(start+i)*H+h)*D);
      if(dense)for(int d=0;d<D;++d)z.pfx[i*D+d]=gp[(int64_t(start+i)*H+h)*D+d]+(i?z.pfx[(i-1)*D+d]:0.f);
     }
     KC_TICK(2);
     // Incoming-state rows use inclusive channelwise decay. No positive exponents.
     alignas(64) float cumulative[D];std::fill(cumulative,cumulative+D,1.f);
     if(canonical&&(cache_variant&8))kc_incoming_bf16(z.rb.data(),z.q.data(),z.k.data(),z.e.data(),m,cumulative);else{
     for(int i=0;i<m;++i){
      if(dense)for(int d=0;d<D;d+=16)at::vec::Vectorized<float>::loadu(z.pfx.data()+i*D+d).exp().store(cumulative+d);
      for(int d=0;d<D;++d){if(!dense)cumulative[d]*=z.e[i*D+d];z.r[i*D+d]=z.k[i*D+d]*cumulative[d];z.r[(m+i)*D+d]=z.q[i*D+d]*cumulative[d];}
     }
     }
     KC_TICK(3);
     if(canonical){
      if(tune&1)blocked_state(z.bp.data(),state);else{
      // Incoming state read: pack canonical S[V,K] directly as VNNI S^T[K,V].
      alignas(64) int offsets[16];for(int lane=0;lane<16;++lane)offsets[lane]=lane*D;
      auto offv=_mm512_load_si512(offsets);
      for(int k0=0;k0<D;k0+=2)for(int v0=0;v0<D;v0+=16){
       auto a=(__m256i)_mm512_cvtneps_pbh(_mm512_i32gather_ps(offv,state+v0*D+k0,4));
       auto b=(__m256i)_mm512_cvtneps_pbh(_mm512_i32gather_ps(offv,state+v0*D+k0+1,4));
       auto lo=_mm256_unpacklo_epi16(a,b),hi=_mm256_unpackhi_epi16(a,b);
       _mm256_storeu_si256((__m256i*)(z.bp.data()+k0*D+2*v0),_mm256_permute2x128_si256(lo,hi,0x20));
       _mm256_storeu_si256((__m256i*)(z.bp.data()+k0*D+2*v0+16),_mm256_permute2x128_si256(lo,hi,0x31));
      }
      }
      if(!(cache_variant&8))for(int i=0;i<2*m;++i)for(int d=0;d<D;d+=16)_mm256_storeu_si256((__m256i*)(z.rb.data()+i*D+d),(__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(z.r.data()+i*D+d)));
      KC_TICK(4);
      at::native::cpublas::brgemm(2*m,D,D,D,D,D,false,z.rb.data(),z.bp.data(),z.inter.data());
      KC_TICK(5);
     }else mm(2*m,D,D,z.r.data(),D,z.s.data(),D,z.inter.data(),D,false,amx,z.rb.data(),z.bp.data());
     // Bounded safe-gate diagonal blocks: 16 rows, centered per key channel.
     // The K3 bound [-5,0] limits diagonal exponent span to 75 (< FP32/BF16 range).
     // Noncausal entries are discarded after dense products; recurrence remains causal.
     if(dense){
      constexpr int BLOCK=16;alignas(64) float scores[2*BLOCK*BLOCK];
      for(int i0=0;i0<m;i0+=BLOCK){
       int mi=std::min(BLOCK,m-i0),anchor=i0;
       constexpr float fixed_shift=37.5f; // depends only on gate bound and fixed tile size
       for(int i=0;i<mi;++i)for(int d=0;d<D;d+=16){
        auto decay=(at::vec::Vectorized<float>::loadu(z.pfx.data()+(i0+i)*D+d)-(at::vec::Vectorized<float>::loadu(z.pfx.data()+anchor*D+d)-at::vec::Vectorized<float>(fixed_shift))).exp();
        (at::vec::Vectorized<float>::loadu(z.q.data()+(i0+i)*D+d)*decay).store(z.r.data()+i*D+d);
        (at::vec::Vectorized<float>::loadu(z.k.data()+(i0+i)*D+d)*decay).store(z.r.data()+(mi+i)*D+d);
       }
       for(int j0=0;j0<=i0;j0+=BLOCK){
        int nj=std::min(BLOCK,m-j0);
        for(int j=0;j<nj;++j){
         alignas(64) float weighted[D];
         for(int d=0;d<D;d+=16){auto decay=(at::vec::Vectorized<float>::loadu(z.pfx.data()+anchor*D+d)-at::vec::Vectorized<float>(fixed_shift)-at::vec::Vectorized<float>::loadu(z.pfx.data()+(j0+j)*D+d)).exp();(at::vec::Vectorized<float>::loadu(z.k.data()+(j0+j)*D+d)*decay).store(weighted+d);}
         for(int d=0;d<D;++d)z.kend[d*C+j]=weighted[d];
        }
        for(int d=0;d<D;++d)for(int j=nj;j<BLOCK;++j)z.kend[d*C+j]=0.f;
        mm(2*mi,BLOCK,D,z.r.data(),D,z.kend.data(),C,scores,BLOCK,false,amx,z.rb.data(),z.bp.data());
        for(int i=0;i<mi;++i)for(int j=0;j<nj && j0+j<=i0+i;++j){z.coeff[(i0+i)*C+j0+j]=scores[i*BLOCK+j];if(j0+j<i0+i)z.a[(i0+i)*C+j0+j]=bet[(start+i0+i)*H+h]*scores[(mi+i)*BLOCK+j];}
       }
      }
     }else{
     if(cache_variant&4)kc_coeff_regs(z.coeff.data(),z.a.data(),z.q.data(),z.k.data(),z.e.data(),bet+int64_t(start)*H,m,C,H,h);else{
     // Stable within-chunk coefficients; channel products replace repeated exp calls.
     for(int i=0;i<m;++i){
      alignas(64) float decay[D];std::fill(decay,decay+D,1.f);
      for(int j=i;j>=0;--j){
       __m512 aq=_mm512_setzero_ps(),ak=_mm512_setzero_ps();
       for(int d=0;d<D;d+=16){auto ev=_mm512_load_ps(decay+d);if(j<i){ev=_mm512_mul_ps(ev,_mm512_loadu_ps(z.e.data()+(j+1)*D+d));_mm512_store_ps(decay+d,ev);}auto weighted=_mm512_mul_ps(ev,_mm512_loadu_ps(z.k.data()+j*D+d));aq=_mm512_fmadd_ps(_mm512_loadu_ps(z.q.data()+i*D+d),weighted,aq);ak=_mm512_fmadd_ps(_mm512_loadu_ps(z.k.data()+i*D+d),weighted,ak);}
       z.coeff[i*C+j]=_mm512_reduce_add_ps(aq);if(j<i)z.a[i*C+j]=bet[(start+i)*H+h]*_mm512_reduce_add_ps(ak);
      }
     }
     }
     }
     KC_TICK(6);
     // Current-row residency; panel outer loop limits reusable Delta bytes.
     if(cache_variant&3) {
      const BF* vv=vp+int64_t(start)*vs+h*vh;
      const float* bb=bet+int64_t(start)*H;
      switch(cache_variant&3){
       case 1:kc_solve_128(z.delta.data(),z.a.data(),z.inter.data(),vv,bb,m,C,vs,H,h);break;
       case 2:kc_solve_64(z.delta.data(),z.a.data(),z.inter.data(),vv,bb,m,C,vs,H,h);break;
       case 3:kc_solve_32(z.delta.data(),z.a.data(),z.inter.data(),vv,bb,m,C,vs,H,h);break;
      }
     }else{
     // L delta = beta*(v - incoming prediction), unit-lower-triangular L.
     for(int i=0;i<m;++i){
      for(int d=0;d<D;++d)z.delta[i*D+d]=bet[(start+i)*H+h]*(float(vp[(start+i)*vs+h*vh+d])-z.inter[i*D+d]);
      for(int j=0;j<i;++j)for(int d=0;d<D;d+=16){auto delta=_mm512_fnmadd_ps(_mm512_set1_ps(z.a[i*C+j]),_mm512_loadu_ps(z.delta.data()+j*D+d),_mm512_loadu_ps(z.delta.data()+i*D+d));_mm512_storeu_ps(z.delta.data()+i*D+d,delta);}
     }
     }
     KC_TICK(7);
     mm(m,D,C,z.coeff.data(),C,z.delta.data(),D,z.inter.data()+m*D,D,true,amx,z.ab.data(),z.bp.data());
     KC_TICK(8);
     for(int i=0;i<m;++i)for(int d=0;d<D;++d)op[(int64_t(start+i)*H+h)*D+d]=BF(z.inter[(m+i)*D+d]);
     KC_TICK(9);
     if(canonical){
      // Fused reverse decay scan and BF16/VNNI construction, no K_weighted FP32 matrix.
      if(tune&16){std::fill(z.bp.begin()+((m+1)/2)*2*D,z.bp.begin()+C*D,BF(0));if(!(tune&2))std::fill(z.kb.begin(),z.kb.end(),BF(0));}
      else{std::fill(z.bp.begin(),z.bp.end(),BF(0));std::fill(z.kb.begin(),z.kb.end(),BF(0));}
      alignas(64) float tail[D];std::fill(tail,tail+D,1.f);
      if(tune&4)paired_weight(z.bp.data(),z.k.data(),z.e.data(),m,D,tail);else{
      for(int j=m-1;j>=0;--j)for(int d=0;d<D;d+=16){
       auto w=_mm512_mul_ps(_mm512_loadu_ps(z.k.data()+j*D+d),_mm512_load_ps(tail+d));
       _mm512_store_ps(tail+d,_mm512_mul_ps(_mm512_load_ps(tail+d),_mm512_loadu_ps(z.e.data()+j*D+d)));
       if(j%2)_mm512_storeu_ps(z.kend.data()+d,w);
       else{
        auto a=(__m256i)_mm512_cvtneps_pbh(w);auto b=(__m256i)_mm512_cvtneps_pbh(j+1<m?_mm512_loadu_ps(z.kend.data()+d):_mm512_setzero_ps());
        auto lo=_mm256_unpacklo_epi16(a,b),hi=_mm256_unpackhi_epi16(a,b);
        _mm256_storeu_si256((__m256i*)(z.bp.data()+j*D+2*d),_mm256_permute2x128_si256(lo,hi,0x20));
        _mm256_storeu_si256((__m256i*)(z.bp.data()+j*D+2*d+16),_mm256_permute2x128_si256(lo,hi,0x31));
       }
      }
      }
      if(tune&2)blocked_delta(z.kb.data(),z.delta.data(),m,D,C,D);else{
      alignas(64) int offsets[16];for(int lane=0;lane<16;++lane)offsets[lane]=lane*D;auto offv=_mm512_load_si512(offsets);
      for(int value=0;value<D;++value)for(int j=0;j<m;j+=16){int count=std::min(16,m-j);__mmask16 mask=(1u<<count)-1;
       auto vals=_mm512_mask_i32gather_ps(_mm512_setzero_ps(),mask,offv,z.delta.data()+j*D+value,4);
       _mm256_storeu_si256((__m256i*)(z.kb.data()+value*C+j),(__m256i)_mm512_cvtneps_pbh(vals));
      }
      }
      KC_TICK(10);
      for(int value=0;value<D;++value)for(int d=0;d<D;d+=16)_mm512_storeu_ps(state+value*D+d,_mm512_mul_ps(_mm512_loadu_ps(state+value*D+d),_mm512_load_ps(tail+d)));
      KC_TICK(11);
      at::native::cpublas::brgemm(D,D,C,C,D,D,true,z.kb.data(),z.bp.data(),state);
      KC_TICK(12);
      continue;
     }
     // Outgoing state: channelwise decay plus one multirow delta update.
     alignas(64) float decay[D];std::fill(decay,decay+D,1.f);
     for(int j=m-1;j>=0;--j){
      if(dense)for(int d=0;d<D;d+=16)(at::vec::Vectorized<float>::loadu(z.pfx.data()+(m-1)*D+d)-at::vec::Vectorized<float>::loadu(z.pfx.data()+j*D+d)).exp().store(decay+d);
      for(int d=0;d<D;++d){if(!dense && j<m-1)decay[d]*=z.e[(j+1)*D+d];z.kend[d*C+j]=z.k[j*D+d]*decay[d];}
     }
     // Dense coefficient scratch occupied columns beyond a short tail.
     for(int d=0;d<D;++d)for(int j=m;j<C;++j)z.kend[d*C+j]=0.f;
     for(int d=0;d<D;++d)for(int value=0;value<D;++value)z.s[d*D+value]*=cumulative[d];
     mm(D,D,C,z.kend.data(),C,z.delta.data(),D,z.s.data(),D,true,amx,z.kb.data(),z.bp.data());
    }
    at::native::cpublas::brgemm_release();
   }
   if(selected!=8)for(int value=0;value<D;++value)for(int key=0;key<D;++key)state[value*D+key]=z.s[key*D+value];
  }
 });
 return {output,final};
}

at::Tensor reference_update(const at::Tensor& k,const at::Tensor& delta,const at::Tensor& alpha,const at::Tensor& states,const at::Tensor& idx,const at::Tensor& cu,int64_t chunk,int64_t mode){
 TORCH_CHECK(k.device().is_cpu() && delta.device().is_cpu() && alpha.device().is_cpu() && idx.device().is_cpu() && cu.device().is_cpu() && k.scalar_type()==at::kFloat && k.dim()==3 && k.size(2)==D && k.is_contiguous(),"k FP32 [T,H,128]");
 TORCH_CHECK(delta.sizes()==k.sizes() && alpha.sizes()==k.sizes() && delta.scalar_type()==at::kFloat && alpha.scalar_type()==at::kFloat && delta.is_contiguous() && alpha.is_contiguous(),"delta/alpha FP32");
 int64_t T=k.size(0),H=k.size(1),N=idx.numel(),C=chunk;
 TORCH_CHECK(states.device().is_cpu() && states.scalar_type()==at::kFloat && states.dim()==4 && states.size(1)==H && states.size(2)==D && states.size(3)==D && states.is_contiguous(),"state [pool,H,V,K]");
 TORCH_CHECK(idx.dim()==1 && cu.dim()==1 && idx.scalar_type()==at::kInt && cu.scalar_type()==at::kInt && idx.is_contiguous() && cu.is_contiguous() && cu.numel()==N+1,"int32 indices/cu");
 TORCH_CHECK(C==16 || C==32 || C==64,"C16/32/64");TORCH_CHECK(mode>=0 && mode<=4,"mode0..4");auto ip=idx.data_ptr<int32_t>(),cp=cu.data_ptr<int32_t>();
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
     }else if(mode==3){for(int d=0;d<D;++d){z.kend[d*C+j]=weighted[d];z.delta[j*D+d]=dp[off+d];}}
     else {for(int d=0;d<D;++d){z.kend[j*D+d]=weighted[d];z.delta[d*C+j]=dp[off+d];}}
    }
    if(mode==0 || mode==4){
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
     if(mode==0 || mode==4)at::native::cpublas::brgemm(D,D,C,C,D,D,true,z.kb.data(),z.bp.data(),state);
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
 at::parallel_for(0,T*H,0,[&](int64_t lo,int64_t hi){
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


// Dedicated, persistent KDA executor. Include after global ScopedFTZ.
// Owns std::threads only: does not resize OpenMP teams or alter caller affinity.
// Explicit OMP_PLACES is the allocation authority; each selected CPU is verified
// by setting/getting the dedicated worker's own affinity before accepting jobs.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>
#include <sys/syscall.h>
#include <unistd.h>

namespace kda_cache_vecnorm_pool {
inline int64_t clock_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline bool& worker_context() { static thread_local bool value = false; return value; }
inline bool& caller_dispatching() { static thread_local bool value = false; return value; }
struct DispatchScope {
  DispatchScope() {
    TORCH_CHECK(!worker_context() && !caller_dispatching(),
                "recursive dedicated KDA pool dispatch is unsupported");
    caller_dispatching() = true;
  }
  ~DispatchScope() { caller_dispatching() = false; }
};
inline std::mutex& dispatch_mutex() { static std::mutex mutex; return mutex; }
inline bool legal_workers(int workers) {
  return workers == 1 || workers == 4 || workers == 8 || workers == 16 ||
         workers == 32 || workers == 64;
}

// Supports explicit OpenMP resource intervals {cpu:count:stride} and place
// intervals {cpu-list}:count:stride. Abstract names and exclusions are rejected;
// no implicit expansion from the already-pinned master thread is performed.
class PlacesParser {
 public:
  explicit PlacesParser(const std::string& text) : text_(text) {}
  std::vector<int> parse() {
    std::vector<int> result;
    std::set<int> seen;
    whitespace();
    if (position_ == text_.size() || text_[position_] != '{') fail("explicit braces required");
    while (position_ < text_.size()) {
      expect('{');
      std::vector<int> base;
      for (;;) {
        const int64_t first = integer(false);
        int64_t count = 1, stride = 1;
        if (consume(':')) {
          count = integer(false);
          if (consume(':')) stride = integer(true);
        }
        interval_valid(count, stride);
        for (int64_t i = 0; i < count; ++i) base.push_back(cpu(first + i * stride));
        if (!consume(',')) break;
      }
      expect('}');
      int64_t repetitions = 1, place_stride = 1;
      if (consume(':')) {
        repetitions = integer(false);
        if (consume(':')) place_stride = integer(true);
      }
      interval_valid(repetitions, place_stride);
      for (int64_t i = 0; i < repetitions; ++i) {
        for (int b : base) {
          const int value = cpu(int64_t(b) + i * place_stride);
          if (seen.insert(value).second) result.push_back(value);
        }
      }
      whitespace();
      if (position_ == text_.size()) break;
      expect(',');
      whitespace();
      if (position_ == text_.size()) fail("trailing comma");
    }
    if (result.empty()) fail("empty allocation");
    return result;
  }
 private:
  const std::string& text_;
  size_t position_ = 0;
  [[noreturn]] void fail(const char* reason) const {
    throw std::invalid_argument(std::string("Invalid explicit OMP_PLACES at byte ") +
                                std::to_string(position_) + ": " + reason);
  }
  void whitespace() {
    while (position_ < text_.size() &&
           (text_[position_] == ' ' || text_[position_] == '\t' ||
            text_[position_] == '\n' || text_[position_] == '\r')) ++position_;
  }
  bool consume(char ch) {
    whitespace();
    if (position_ < text_.size() && text_[position_] == ch) { ++position_; return true; }
    return false;
  }
  void expect(char ch) { if (!consume(ch)) fail("unexpected token"); }
  int64_t integer(bool signed_value) {
    whitespace();
    int sign = 1;
    if (signed_value && position_ < text_.size() &&
        (text_[position_] == '-' || text_[position_] == '+')) {
      if (text_[position_] == '-') sign = -1;
      ++position_;
    }
    if (position_ == text_.size() || text_[position_] < '0' || text_[position_] > '9')
      fail("integer required");
    int64_t value = 0;
    while (position_ < text_.size() && text_[position_] >= '0' && text_[position_] <= '9') {
      value = value * 10 + (text_[position_] - '0');
      if (value > CPU_SETSIZE) fail("resource/interval exceeds supported CPU set");
      ++position_;
    }
    return sign * value;
  }
  void interval_valid(int64_t count, int64_t stride) {
    if (count < 1 || count > CPU_SETSIZE || stride == 0) fail("invalid interval");
  }
  int cpu(int64_t value) {
    if (value < 0 || value >= CPU_SETSIZE) fail("CPU outside supported CPU set");
    return static_cast<int>(value);
  }
};

inline std::string allocation_spec() {
  const char* places = std::getenv("OMP_PLACES");
  TORCH_CHECK(places && *places,
              "Dedicated KDA pool requires explicit allocated OMP_PLACES");
  return std::string(places);
}
inline std::vector<int> interleaved_cpus(const std::vector<int>& allocated) {
  // This project's physical domains are 0..39,40..79,80..119. Interleave
  // selected resources across these domains; other explicitly allocated IDs
  // remain legal but follow the known physical-core groups.
  std::array<std::vector<int>, 3> groups;
  std::vector<int> other;
  for (int cpu : allocated) {
    if (cpu < 120) groups[cpu / 40].push_back(cpu);
    else other.push_back(cpu);
  }
  for (auto& group : groups) std::sort(group.begin(), group.end());
  std::sort(other.begin(), other.end());
  std::vector<int> result;
  for (size_t i = 0;; ++i) {
    bool inserted = false;
    for (const auto& group : groups) {
      if (i < group.size()) { result.push_back(group[i]); inserted = true; }
    }
    if (!inserted) break;
  }
  result.insert(result.end(), other.begin(), other.end());
  return result;
}
inline void pin_and_validate(int cpu) {
  cpu_set_t target, actual;
  CPU_ZERO(&target); CPU_SET(cpu, &target);
  int error = pthread_setaffinity_np(pthread_self(), sizeof(target), &target);
  if (error) throw std::system_error(error, std::generic_category(),
                                     "pin dedicated KDA worker to CPU " + std::to_string(cpu));
  CPU_ZERO(&actual);
  error = pthread_getaffinity_np(pthread_self(), sizeof(actual), &actual);
  if (error) throw std::system_error(error, std::generic_category(),
                                     "read dedicated KDA worker affinity");
  if (CPU_COUNT(&actual) != 1 || !CPU_ISSET(cpu, &actual) || sched_getcpu() != cpu)
    throw std::runtime_error("Dedicated KDA worker affinity validation failed for CPU " +
                             std::to_string(cpu));
}

class WorkerPool {
 public:
  explicit WorkerPool(std::vector<int> cpus)
      : cpus_(std::move(cpus)), workers_(static_cast<int>(cpus_.size())) {
    const int64_t start = clock_ns();
    threads_.reserve(workers_);
    try {
      for (int i = 0; i < workers_; ++i) threads_.emplace_back([this, i] { worker_loop(i); });
      std::unique_lock<std::mutex> lock(mutex_);
      ready_cv_.wait(lock, [&] { return ready_ == workers_; });
      const auto error = startup_error_;
      lock.unlock();
      if (error) std::rethrow_exception(error);
      setup_ns_ = clock_ns() - start;
    } catch (...) {
      stop_and_join();
      throw;
    }
  }
  WorkerPool(const WorkerPool&) = delete;
  WorkerPool& operator=(const WorkerPool&) = delete;
  ~WorkerPool() {
    std::lock_guard<std::mutex> caller_lock(call_mutex_);
    stop_and_join();
  }
  int64_t setup_ns() const { return setup_ns_; }
  const std::vector<int>& cpus() const { return cpus_; }

  void run(int64_t tasks, const std::function<void(int64_t)>& function) {
    std::lock_guard<std::mutex> caller_lock(call_mutex_);
    // Copying the callable may throw before publishing a job. Once published,
    // its captures remain alive until every worker acknowledges completion.
    std::function<void(int64_t)> owned_function = function;
    std::unique_lock<std::mutex> lock(mutex_);
    if (stopping_) throw std::runtime_error("Dedicated KDA pool already stopped");
    function_ = std::move(owned_function);
    tasks_ = tasks;
    remaining_ = workers_;
    job_error_ = nullptr;
    cancelled_.store(false, std::memory_order_relaxed);
    ++generation_;
    work_cv_.notify_all();
    done_cv_.wait(lock, [&] { return remaining_ == 0; });
    const auto error = job_error_;
    function_ = {};
    lock.unlock();
    if (error) std::rethrow_exception(error);
  }
 private:
  std::vector<int> cpus_;
  const int workers_;
  std::vector<std::thread> threads_;
  std::mutex mutex_, call_mutex_;
  std::condition_variable work_cv_, done_cv_, ready_cv_;
  std::function<void(int64_t)> function_;
  std::exception_ptr startup_error_, job_error_;
  std::atomic<bool> cancelled_{false};
  uint64_t generation_ = 0;
  int64_t tasks_ = 0, setup_ns_ = 0;
  int ready_ = 0, remaining_ = 0;
  bool stopping_ = false;

  void stop_and_join() noexcept {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    work_cv_.notify_all();
    for (auto& thread : threads_) {
      if (thread.joinable()) thread.join();
    }
  }
  void worker_loop(int worker) noexcept {
    std::exception_ptr initialization_error;
    try { pin_and_validate(cpus_[worker]); }
    catch (...) { initialization_error = std::current_exception(); }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (initialization_error && !startup_error_) startup_error_ = initialization_error;
      ++ready_;
    }
    ready_cv_.notify_one();
    if (initialization_error) return;
    worker_context() = true;
    ::ScopedFTZ ftz;
    uint64_t seen_generation = 0;
    for (;;) {
      int64_t tasks;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        work_cv_.wait(lock, [&] { return stopping_ || generation_ != seen_generation; });
        if (stopping_) break;
        seen_generation = generation_;
        tasks = tasks_;
      }
      // Contiguous static ranges, including empty ranges when tasks < workers.
      // Quotient/remainder arithmetic avoids tasks*worker overflow.
      const int64_t quotient = tasks / workers_, remainder = tasks % workers_;
      const int64_t lo = int64_t(worker) * quotient + std::min<int64_t>(worker, remainder);
      const int64_t hi = lo + quotient + (worker < remainder ? 1 : 0);
      std::exception_ptr error;
      try {
        for (int64_t task = lo; task < hi; ++task) {
          if (cancelled_.load(std::memory_order_relaxed)) break;
          function_(task);
        }
      } catch (...) {
        error = std::current_exception();
        cancelled_.store(true, std::memory_order_relaxed);
      }
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (error && !job_error_) job_error_ = error;
        --remaining_;
        if (remaining_ == 0) done_cv_.notify_one();
      }
    }
    worker_context() = false;
  }
};

struct Registry {
  std::mutex mutex;
  std::map<int, std::unique_ptr<WorkerPool>> pools;
  std::string frozen_allocation;
  WorkerPool& get(int workers) {
    const std::string spec = allocation_spec();
    std::lock_guard<std::mutex> lock(mutex);
    TORCH_CHECK(pools.empty() || spec == frozen_allocation,
                "OMP_PLACES changed after dedicated KDA pool creation; use a fresh process");
    auto found = pools.find(workers);
    if (found != pools.end()) return *found->second;
    auto cpus = interleaved_cpus(PlacesParser(spec).parse());
    TORCH_CHECK(cpus.size() >= static_cast<size_t>(workers),
                "Allocated OMP_PLACES has fewer CPUs than requested KDA workers");
    cpus.resize(workers);
    auto pool = std::make_unique<WorkerPool>(std::move(cpus));
    auto* result = pool.get();
    if (pools.empty()) frozen_allocation = spec;
    pools.emplace(workers, std::move(pool));
    return *result;
  }
};
inline Registry& registry() { static Registry value; return value; }

inline void run_tasks(int workers, int64_t tasks,
                      const std::function<void(int64_t)>& function) {
  TORCH_CHECK(legal_workers(workers), "KDA pool workers must be 1,4,8,16,32,64");
  TORCH_CHECK(tasks >= 0 && (tasks == 0 || bool(function)),
              "KDA pool requires nonnegative tasks and a callable for live tasks");
  if (tasks == 0) return;
  DispatchScope context;
  std::lock_guard<std::mutex> serial(dispatch_mutex());
  if (workers == 1) {
    // The explicitly serial path does not create a worker or change the caller.
    ::ScopedFTZ ftz;
    for (int64_t task = 0; task < tasks; ++task) function(task);
  } else {
    registry().get(workers).run(tasks, function);
  }
}

// Columns: worker_id, requested_cpu, actual_cpu, affinity_count, Linux TID.
// Probes the actual pool workers through their normal dispatch mechanism.
// workers=1 describes the unchanged caller, with requested_cpu=-1.
inline at::Tensor mapping(int workers) {
  TORCH_CHECK(legal_workers(workers), "KDA pool workers must be 1,4,8,16,32,64");
  DispatchScope context;
  std::lock_guard<std::mutex> serial(dispatch_mutex());
  auto result = at::empty({workers, 5}, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
  auto* data = result.data_ptr<int64_t>();
  auto probe = [&](int64_t worker, int requested) {
    cpu_set_t affinity;
    CPU_ZERO(&affinity);
    const int error = pthread_getaffinity_np(pthread_self(), sizeof(affinity), &affinity);
    if (error) throw std::system_error(error, std::generic_category(), "probe KDA pool affinity");
    const int actual = sched_getcpu(), count = CPU_COUNT(&affinity);
    if (requested >= 0 && (count != 1 || !CPU_ISSET(requested, &affinity) || actual != requested))
      throw std::runtime_error("Dedicated KDA pool affinity changed after initialization");
    auto* row = data + worker * 5;
    row[0] = worker; row[1] = requested; row[2] = actual; row[3] = count;
    row[4] = static_cast<int64_t>(syscall(SYS_gettid));
  };
  if (workers == 1) probe(0, -1);
  else {
    auto& pool = registry().get(workers);
    pool.run(workers, [&](int64_t worker) { probe(worker, pool.cpus()[worker]); });
  }
  return result;
}

// Records thread creation + constructor affinity-validation time. A caller's
// cold run includes parsing/registry setup as well; warm measurements must
// explicitly report/exclude first creation rather than silently amortize it.
inline int64_t setup_ns(int workers) {
  TORCH_CHECK(legal_workers(workers), "KDA pool workers must be 1,4,8,16,32,64");
  if (workers == 1) return 0;
  TORCH_CHECK(!worker_context(), "pool setup query from its own worker is unsupported");
  return registry().get(workers).setup_ns();
}
} // namespace kda_cache_vecnorm_pool

// Isolated KDA short/decode execution candidates.
// Include after the global BF, D, ScopedFTZ and norm_row_vecnorm definitions.
// Activated log-gates and activated beta; canonical FP32 state [slot,H,V,K].
// No persistent input values, no full chunk scratch, no model-wide thread changes.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <tuple>

namespace kda_cache_vecnorm_decode {
inline thread_local bool dedicated_executor=false;
using Result = std::tuple<at::Tensor, at::Tensor>;

// Separate parallel region + static loop is the combined parallel-for mapping,
// but scopes FTZ once per worker rather than once per row task. Each phase ends
// with the OpenMP barrier. workers=1 bypasses the OpenMP runtime completely.
template <class F>
inline void run_tasks(int64_t tasks, int workers, const F& task) {
  if (tasks == 0) return;
  if(dedicated_executor){kda_cache_vecnorm_pool::run_tasks(workers,tasks,std::function<void(int64_t)>(task));return;}
  if (workers == 1) {
    ::ScopedFTZ ftz;
    for (int64_t j = 0; j < tasks; ++j) task(j);
  } else {
#pragma omp parallel num_threads(workers)
    {
      ::ScopedFTZ ftz;
#pragma omp for schedule(static)
      for (int64_t j = 0; j < tasks; ++j) task(j);
    }
  }
}

inline Result decode(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& g, const at::Tensor& beta, const at::Tensor& states,
    const at::Tensor& indices, const at::Tensor& cu,
    int64_t rows, int64_t workers, int64_t style) {
  TORCH_CHECK(
      q.device().is_cpu() && k.device().is_cpu() && v.device().is_cpu() &&
      g.device().is_cpu() && beta.device().is_cpu() && states.device().is_cpu() &&
      indices.device().is_cpu() && cu.device().is_cpu(),
      "KDA flow decode requires CPU tensors");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16 && q.dim() == 3 &&
              q.size(2) == D && q.stride(2) == 1 &&
              q.stride(0) >= 0 && q.stride(1) >= 0,
              "q: BF16 [T,H,128], contiguous channels and nonnegative strides");
  TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes() &&
              k.scalar_type() == at::kBFloat16 &&
              v.scalar_type() == at::kBFloat16 &&
              k.stride(2) == 1 && v.stride(2) == 1 &&
              k.stride(0) >= 0 && k.stride(1) >= 0 &&
              v.stride(0) >= 0 && v.stride(1) >= 0,
              "k/v: matching BF16 shape, contiguous channels and nonnegative strides");
  const int64_t T = q.size(0), H = q.size(1);
  TORCH_CHECK(H > 0, "KDA flow decode requires at least one head");
  TORCH_CHECK(g.sizes() == q.sizes() && g.scalar_type() == at::kFloat &&
              g.is_contiguous(), "g: contiguous FP32 activated log-gate [T,H,128]");
  TORCH_CHECK(beta.scalar_type() == at::kFloat && beta.dim() == 2 &&
              beta.size(0) == T && beta.size(1) == H && beta.is_contiguous(),
              "beta: contiguous FP32 activated beta [T,H]");
  TORCH_CHECK(states.scalar_type() == at::kFloat && states.dim() == 4 &&
              states.size(1) == H && states.size(2) == D &&
              states.size(3) == D && states.is_contiguous(),
              "state: contiguous FP32 [pool,H,V=128,K=128]");
  TORCH_CHECK(indices.scalar_type() == at::kInt && indices.dim() == 1 &&
              indices.is_contiguous() && cu.scalar_type() == at::kInt &&
              cu.dim() == 1 && cu.is_contiguous() &&
              cu.numel() == indices.numel() + 1,
              "indices/cu: contiguous int32 vectors, cu has N+1 entries");
  TORCH_CHECK(rows == 128 || rows == 64 || rows == 32,
              "decode value rows must be 128,64,32");
  TORCH_CHECK(workers == 1 || workers == 4 || workers == 8 ||
              workers == 16 || workers == 32 || workers == 48 || workers == 64 || workers == 80 || workers == 96,
              "decode workers must be 1,4,8,16,32,64");
  TORCH_CHECK(style >= 0 && style <= 2,
              "decode style: 0=fused,1=normalize-once,2=readout-algebra");

  const int64_t N = indices.numel(), R = D / rows;
  const auto* ip = indices.data_ptr<int32_t>();
  const auto* cp = cu.data_ptr<int32_t>();
  TORCH_CHECK(cp[0] == 0 && int64_t(cp[N]) == T, "cu must cover all tokens");
  for (int64_t n = 0; n < N; ++n) {
    TORCH_CHECK(cp[n] >= 0 && cp[n] <= cp[n + 1] &&
                int64_t(cp[n + 1]) <= T && cp[n + 1] - cp[n] <= 16,
                "every sequence must be a short append of 0..16 tokens");
    TORCH_CHECK(ip[n] >= -1 && int64_t(ip[n]) < states.size(0),
                "state slot must be -1 or a valid committed slot");
    for (int64_t j = 0; j < n; ++j) {
      TORCH_CHECK(ip[n] < 0 || ip[n] != ip[j],
                  "live decode sequences must own distinct state slots");
    }
  }
  TORCH_CHECK(H <= std::numeric_limits<int64_t>::max() / R &&
              (N == 0 || H * R <= std::numeric_limits<int64_t>::max() / N),
              "decode task count overflow");

  // Fresh output ownership for each call. A live value-row task overwrites all
  // its token outputs; invalid slots keep zero-output semantics explicitly.
  auto output = kda_cache_vecnorm_reference::flow_empty_output(q,indices,cu);
  auto* op = output.data_ptr<BF>();
  for (int64_t n = 0; n < N; ++n) {
    if (ip[n] == -1) {
      std::fill(op + int64_t(cp[n]) * H * D,
                op + int64_t(cp[n + 1]) * H * D, BF(0));
    }
  }
  if (T == 0 || N == 0) return {output, states};

  const auto* qp = q.data_ptr<BF>();
  const auto* kp = k.data_ptr<BF>();
  const auto* vp = v.data_ptr<BF>();
  const auto* gp = g.data_ptr<float>();
  const auto* bp = beta.data_ptr<float>();
  auto* sp = states.data_ptr<float>();
  const int64_t qs = q.stride(0), qh = q.stride(1);
  const int64_t ks = k.stride(0), kh = k.stride(1);
  const int64_t vs = v.stride(0), vh = v.stride(1);
  const int nt = static_cast<int>(workers);

  // This storage is valid only within this call. The first phase completes
  // before any row task consumes it; invalid/empty sequences are never read.
  at::Tensor normalized;
  float* normalized_data = nullptr;
  if (style == 1) {
    normalized = at::empty({T, H, 3, D}, q.options().dtype(at::kFloat));
    normalized_data = normalized.data_ptr<float>();
    run_tasks(N * H, nt, [&](int64_t task) {
      const int64_t n = task / H, h = task % H;
      if (ip[n] < 0) return;
      for (int64_t t = cp[n]; t < cp[n + 1]; ++t) {
        float* p = normalized_data + (t * H + h) * (3 * D);
        ::norm_row_vecnorm(p, p + D, p + 2 * D,
                   qp + t * qs + h * qh, kp + t * ks + h * kh,
                   gp + (t * H + h) * D);
      }
    });
  }

  run_tasks(N * H * R, nt, [&](int64_t task) {
    const int64_t n = task / (H * R);
    const int64_t h = (task / R) % H;
    const int64_t v0 = (task % R) * rows;
    if (ip[n] < 0) return;
    float* state = sp + (int64_t(ip[n]) * H + h) * D * D;
    alignas(64) float local_q[D], local_k[D], local_e[D];
    for (int64_t t = cp[n]; t < cp[n + 1]; ++t) {
      const float *qn, *kn, *eg;
      if (style == 1) {
        const float* p = normalized_data + (t * H + h) * (3 * D);
        qn = p; kn = p + D; eg = p + 2 * D;
      } else {
        ::norm_row_vecnorm(local_q, local_k, local_e,
                   qp + t * qs + h * qh, kp + t * ks + h * kh,
                   gp + (t * H + h) * D);
        qn = local_q; kn = local_k; eg = local_e;
      }
      float kq = 0.f;
      if (style == 2) {
        __m512 dot = _mm512_setzero_ps();
        for (int b = 0; b < 8; ++b) {
          dot = _mm512_fmadd_ps(_mm512_loadu_ps(kn + b * 16),
                                _mm512_loadu_ps(qn + b * 16), dot);
        }
        kq = _mm512_reduce_add_ps(dot);
      }
      for (int64_t value = v0; value < v0 + rows; ++value) {
        __m512 live[8];
        __m512 pred = _mm512_setzero_ps();
        __m512 old_readout = _mm512_setzero_ps();
        for (int b = 0; b < 8; ++b) {
          live[b] = _mm512_mul_ps(
              _mm512_loadu_ps(state + value * D + b * 16),
              _mm512_loadu_ps(eg + b * 16));
          pred = _mm512_fmadd_ps(live[b], _mm512_loadu_ps(kn + b * 16), pred);
          if (style == 2) {
            old_readout = _mm512_fmadd_ps(
                live[b], _mm512_loadu_ps(qn + b * 16), old_readout);
          }
        }
        const float delta =
            (float(vp[t * vs + h * vh + value]) - _mm512_reduce_add_ps(pred)) *
            bp[t * H + h];
        __m512 readout = _mm512_setzero_ps();
        for (int b = 0; b < 8; ++b) {
          live[b] = _mm512_fmadd_ps(_mm512_loadu_ps(kn + b * 16),
                                   _mm512_set1_ps(delta), live[b]);
          _mm512_storeu_ps(state + value * D + b * 16, live[b]);
          if (style != 2) {
            readout = _mm512_fmadd_ps(
                live[b], _mm512_loadu_ps(qn + b * 16), readout);
          }
        }
        const float out = style == 2
            ? _mm512_reduce_add_ps(old_readout) + delta * kq
            : _mm512_reduce_add_ps(readout);
        op[(t * H + h) * D + value] = BF(out);
      }
    }
  });
  return {output, states};
}
} // namespace kda_cache_vecnorm_decode

// Bounded-window, shared-preparation KDA prefill candidate.
// Include after the original global BF/D/norm_row_vecnorm/transpose16/store_pair/
// pack_b/blocked_delta/paired_weight helpers. No original source is changed.
// All arithmetic follows canonical mode8: BF16 GEMM operands, FP32 state,
// activated log-gate inputs, FP32 direct triangular substitution.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <tuple>
#include <vector>

namespace kda_cache_vecnorm_prefill {
thread_local bool raw_prepared=false;
thread_local bool profile_enabled=false;
thread_local std::vector<std::array<double,5>> profile_rows;
inline double flow_stamp(){return double(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());}
template<class T> struct PrepBuffer {
 std::vector<T> cleared;std::unique_ptr<T[]> raw;
 PrepBuffer(int64_t n,bool noinit){if(noinit)raw.reset(new T[n]);else cleared.resize(n);}
 T* data(){return raw?raw.get():cleared.data();}
};
using Result = std::tuple<at::Tensor, at::Tensor>;

struct PrepJob {
  int64_t sequence, head, local_chunk, start;
  int m;
};
struct RowJob {
  int64_t sequence, head;
  int value_start;
};
struct PrepWork {
  std::vector<float> q, k, alpha, coeff;
  explicit PrepWork(int C)
      : q(int64_t(C)*D), k(int64_t(C)*D), alpha(int64_t(C)*D),
        coeff(int64_t(C)*C) {}
};
struct RowWork {
  std::vector<BF> state_b, delta_b, delta_t;
  std::vector<float> inter, delta;
  RowWork(int C, int RV)
      : state_b(int64_t(D)*RV), delta_b(int64_t(C)*RV),
        delta_t(int64_t(RV)*C), inter(int64_t(2)*C*RV),
        delta(int64_t(C)*RV) {}
};

// Convert a canonical contiguous [RV,K] state slice into packed S^T[K,RV].
// Every row of the source is loaded contiguously; no gather/full FP32 copy.
inline void pack_state_rows(BF* dst, const float* state, int RV) {
  for (int v=0; v<RV; v+=16) {
    for (int k=0; k<D; k+=16) {
      __m512 x[16], y[16];
      for (int a=0; a<16; ++a)
        x[a] = _mm512_loadu_ps(state + int64_t(v+a)*D+k);
      transpose16(x,y);
      for (int a=0; a<16; a+=2)
        store_pair(dst + int64_t(k+a)*RV + 2*v, y[a], y[a+1]);
    }
  }
}

Result window_prefill(const at::Tensor& q, const at::Tensor& k,
                      const at::Tensor& v, const at::Tensor& g,
                      const at::Tensor& beta, const at::Tensor& states,
                      const at::Tensor& indices, const at::Tensor& cu,
                      int64_t chunk, int64_t window, int64_t value_rows) {
  TORCH_CHECK(q.device().is_cpu() && k.device().is_cpu() &&
              v.device().is_cpu() && g.device().is_cpu() &&
              beta.device().is_cpu() && states.device().is_cpu() &&
              indices.device().is_cpu() && cu.device().is_cpu(),
              "All KDA window-prefill tensors must be CPU tensors");
  TORCH_CHECK(q.scalar_type()==at::kBFloat16 && q.dim()==3 &&
              q.size(2)==D && q.stride(2)==1,
              "q: BF16 [T,H,128], contiguous channel dimension");
  TORCH_CHECK(k.sizes()==q.sizes() && v.sizes()==q.sizes() &&
              k.scalar_type()==at::kBFloat16 &&
              v.scalar_type()==at::kBFloat16 &&
              k.stride(2)==1 && v.stride(2)==1,
              "k/v shapes, dtypes and channel strides must match q");
  TORCH_CHECK(g.sizes()==q.sizes() && g.scalar_type()==at::kFloat &&
              g.is_contiguous(), "g: activated FP32 log gates [T,H,128]");
  const int64_t T=q.size(0), H=q.size(1), N=indices.numel();
  TORCH_CHECK(beta.dim()==2 && beta.size(0)==T && beta.size(1)==H &&
              beta.scalar_type()==at::kFloat && beta.is_contiguous(),
              "beta: activated FP32 [T,H]");
  TORCH_CHECK(states.dim()==4 && states.size(1)==H &&
              states.size(2)==D && states.size(3)==D &&
              states.scalar_type()==at::kFloat && states.is_contiguous(),
              "states: canonical FP32 [slot,H,V,K]");
  TORCH_CHECK(indices.dim()==1 && cu.dim()==1 &&
              indices.scalar_type()==at::kInt && cu.scalar_type()==at::kInt &&
              indices.is_contiguous() && cu.is_contiguous() && cu.numel()==N+1,
              "indices/cu: contiguous int32 vectors, cu has N+1 elements");
  TORCH_CHECK(chunk==16 || chunk==32 || chunk==64 || chunk==128,
              "chunk must be 16,32,64 or 128");
  TORCH_CHECK(window>0, "window must be positive");
  TORCH_CHECK(value_rows==16 || value_rows==32 ||
              value_rows==64 || value_rows==128,
              "value_rows must be 16,32,64 or 128");
  const int C=int(chunk), RV=int(value_rows);
  const auto* ip=indices.data_ptr<int32_t>();
  const auto* cp=cu.data_ptr<int32_t>();
  TORCH_CHECK(cp[0]==0 && cp[N]==T, "cu must cover the packed input");
  std::vector<int64_t> nchunks(N), count(N);
  int64_t maximum_chunks=0;
  for (int64_t n=0; n<N; ++n) {
    TORCH_CHECK(ip[n]>=-1 && ip[n]<states.size(0) && cp[n]<=cp[n+1],
                "valid independent state slots and nondecreasing cu required");
    for (int64_t j=0; j<n; ++j)
      TORCH_CHECK(ip[n]<0 || ip[n]!=ip[j], "state slots must be independent");
    const int64_t length=int64_t(cp[n+1])-cp[n];
    nchunks[n]=(length+C-1)/C;
    if (ip[n]>=0) maximum_chunks=std::max(maximum_chunks,nchunks[n]);
  }
  // Shared output policy: fresh ownership, only invalid-slot ranges require zeros.
  double setup_start=profile_enabled?flow_stamp():0;
  auto output=kda_cache_vecnorm_reference::flow_empty_output(q,indices,cu);
  if (maximum_chunks==0 || H==0) return {output,states};

  const int64_t W=std::min(window,maximum_chunks);
  const int64_t slots=N*H*W;
  const int64_t rb_stride=int64_t(2)*C*D;
  const int64_t coeff_stride=int64_t(C)*C;
  const int64_t w_stride=int64_t(C)*D;
  // Per prepared chunk/head: 6*C*D + 6*C*C + 4*D bytes.
  // These buffers are reused for every bounded window; none scales with total T.
  PrepBuffer<BF> all_rb(slots*rb_stride,raw_prepared), all_coeff(slots*coeff_stride,raw_prepared),
                  all_w(slots*w_stride,raw_prepared);
  PrepBuffer<float> all_a(slots*coeff_stride,raw_prepared), all_tail(slots*D,raw_prepared);
  std::vector<PrepJob> prep_jobs;
  std::vector<RowJob> row_jobs;
  prep_jobs.reserve(slots);
  row_jobs.reserve(N*H*(D/RV));

  const auto* qp=q.data_ptr<BF>();
  const auto* kp=k.data_ptr<BF>();
  const auto* vp=v.data_ptr<BF>();
  const auto* gp=g.data_ptr<float>();
  const auto* bet=beta.data_ptr<float>();
  auto* sp=states.data_ptr<float>();
  auto* op=output.data_ptr<BF>();
  const int64_t qs=q.stride(0), qh=q.stride(1);
  const int64_t ks=k.stride(0), kh=k.stride(1);
  const int64_t vs=v.stride(0), vh=v.stride(1);

  if(profile_enabled)profile_rows.push_back({-1,flow_stamp()-setup_start,0,0,double(slots*(6*C*D+6*C*C+4*D))});
  for (int64_t first_chunk=0; first_chunk<maximum_chunks; first_chunk+=W) {
    prep_jobs.clear(); row_jobs.clear();
    for (int64_t n=0; n<N; ++n) {
      count[n]=ip[n]<0 ? 0 : std::max<int64_t>(0,
          std::min(W,nchunks[n]-first_chunk));
      if (!count[n]) continue;
      for (int64_t h=0; h<H; ++h) {
        for (int64_t c=0; c<count[n]; ++c) {
          const int64_t start=int64_t(cp[n])+(first_chunk+c)*C;
          const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
          prep_jobs.push_back({n,h,c,start,m});
        }
        for (int value=0; value<D; value+=RV)
          row_jobs.push_back({n,h,value});
      }
    }

    double prep_start=profile_enabled?flow_stamp():0;
    // Phase A: all independent chunk/head operand producers in this window.
    at::parallel_for(0,int64_t(prep_jobs.size()),0,
      [&](int64_t lo, int64_t hi) {
      ScopedFTZ denormal_scope;
      PrepWork z(C);
      for (int64_t task=lo; task<hi; ++task) {
        const auto& job=prep_jobs[task];
        const int64_t h=job.head, start=job.start;
        const int m=job.m;
        const int64_t slot=(job.sequence*H+h)*W+job.local_chunk;
        auto* rb=all_rb.data()+slot*rb_stride;
        auto* coeff=all_coeff.data()+slot*coeff_stride;
        auto* a=all_a.data()+slot*coeff_stride;
        auto* wb=all_w.data()+slot*w_stride;
        auto* tail=all_tail.data()+slot*D;
        for (int i=0; i<m; ++i)
          norm_row_vecnorm(z.q.data()+int64_t(i)*D, z.k.data()+int64_t(i)*D,
                   z.alpha.data()+int64_t(i)*D,
                   qp+(start+i)*qs+h*qh, kp+(start+i)*ks+h*kh,
                   gp+((start+i)*H+h)*D);

        alignas(64) float cumulative[D];
        std::fill(cumulative,cumulative+D,1.f);
        for (int i=0; i<m; ++i) {
          for (int d=0; d<D; d+=16) {
            const auto live=_mm512_mul_ps(_mm512_load_ps(cumulative+d),
                _mm512_loadu_ps(z.alpha.data()+int64_t(i)*D+d));
            _mm512_store_ps(cumulative+d,live);
            const auto kr=_mm512_mul_ps(
                _mm512_loadu_ps(z.k.data()+int64_t(i)*D+d),live);
            const auto qr=_mm512_mul_ps(
                _mm512_loadu_ps(z.q.data()+int64_t(i)*D+d),live);
            _mm256_storeu_si256((__m256i*)(rb+int64_t(i)*D+d),
                (__m256i)_mm512_cvtneps_pbh(kr));
            _mm256_storeu_si256((__m256i*)(rb+int64_t(m+i)*D+d),
                (__m256i)_mm512_cvtneps_pbh(qr));
          }
        }

        // Retain precisely the original SIMD reduction/decay order for F/L.
        std::fill(z.coeff.begin(),z.coeff.end(),0.f);
        for (int i=0; i<m; ++i) {
          alignas(64) float decay[D];
          std::fill(decay,decay+D,1.f);
          for (int j=i; j>=0; --j) {
            __m512 aq=_mm512_setzero_ps(), ak=_mm512_setzero_ps();
            for (int d=0; d<D; d+=16) {
              auto ev=_mm512_load_ps(decay+d);
              if (j<i) {
                ev=_mm512_mul_ps(ev,_mm512_loadu_ps(
                    z.alpha.data()+int64_t(j+1)*D+d));
                _mm512_store_ps(decay+d,ev);
              }
              const auto weighted=_mm512_mul_ps(ev,_mm512_loadu_ps(
                  z.k.data()+int64_t(j)*D+d));
              aq=_mm512_fmadd_ps(_mm512_loadu_ps(
                  z.q.data()+int64_t(i)*D+d),weighted,aq);
              ak=_mm512_fmadd_ps(_mm512_loadu_ps(
                  z.k.data()+int64_t(i)*D+d),weighted,ak);
            }
            z.coeff[int64_t(i)*C+j]=_mm512_reduce_add_ps(aq);
            if (j<i) a[int64_t(i)*C+j]=
                bet[(start+i)*H+h]*_mm512_reduce_add_ps(ak);
          }
        }
        for (int64_t p=0; p<coeff_stride; p+=16)
          _mm256_storeu_si256((__m256i*)(coeff+p),
              (__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(z.coeff.data()+p)));

        std::fill(tail,tail+D,1.f);
        // paired_weight requires an aligned tail because it uses load/store_ps.
        // all_tail is a std::vector, so pass an aligned local tail then copy it.
        alignas(64) float reverse_tail[D];
        std::fill(reverse_tail,reverse_tail+D,1.f);
        paired_weight(wb,z.k.data(),z.alpha.data(),m,D,reverse_tail);
        const int padded_pairs=((m+1)/2)*2;
        std::fill(wb+int64_t(padded_pairs)*D,wb+w_stride,BF(0));
        std::copy(reverse_tail,reverse_tail+D,tail);
      }
    });

    double prep_end=profile_enabled?flow_stamp():0;
    // Phase B: independent value rows, causal chunk progression within each row.
    at::parallel_for(0,int64_t(row_jobs.size()),0,
      [&](int64_t lo, int64_t hi) {
      ScopedFTZ denormal_scope;
      RowWork z(C,RV);
      for (int64_t task=lo; task<hi; ++task) {
        const auto& job=row_jobs[task];
        const int64_t n=job.sequence, h=job.head;
        const int value=job.value_start;
        float* state=sp+(int64_t(ip[n])*H+h)*D*D+int64_t(value)*D;
        for (int64_t c=0; c<count[n]; ++c) {
          const int64_t start=int64_t(cp[n])+(first_chunk+c)*C;
          const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
          const int64_t slot=(n*H+h)*W+c;
          const auto* rb=all_rb.data()+slot*rb_stride;
          const auto* coeff=all_coeff.data()+slot*coeff_stride;
          const auto* a=all_a.data()+slot*coeff_stride;
          const auto* wb=all_w.data()+slot*w_stride;
          const auto* tail=all_tail.data()+slot*D;

          pack_state_rows(z.state_b.data(),state,RV);
          at::native::cpublas::brgemm(2*m,RV,D,D,RV,RV,false,
              rb,z.state_b.data(),z.inter.data());
          for (int i=0; i<m; ++i) {
            for (int d=0; d<RV; ++d)
              z.delta[int64_t(i)*RV+d]=bet[(start+i)*H+h]*
                  (float(vp[(start+i)*vs+h*vh+value+d])-
                   z.inter[int64_t(i)*RV+d]);
            for (int j=0; j<i; ++j) {
              for (int d=0; d<RV; d+=16) {
                const auto delta=_mm512_fnmadd_ps(
                    _mm512_set1_ps(a[int64_t(i)*C+j]),
                    _mm512_loadu_ps(z.delta.data()+int64_t(j)*RV+d),
                    _mm512_loadu_ps(z.delta.data()+int64_t(i)*RV+d));
                _mm512_storeu_ps(z.delta.data()+int64_t(i)*RV+d,delta);
              }
            }
          }
          // Readout uses K=C; the short tail must be initialized even if F is 0.
          std::fill(z.delta.begin()+int64_t(m)*RV,z.delta.end(),0.f);
          pack_b(z.delta_b.data(),z.delta.data(),C,RV,RV);
          at::native::cpublas::brgemm(m,RV,C,C,RV,RV,true,
              coeff,z.delta_b.data(),z.inter.data()+int64_t(m)*RV);
          for (int i=0; i<m; ++i)
            for (int d=0; d<RV; ++d)
              op[((start+i)*H+h)*D+value+d]=
                  BF(z.inter[int64_t(m+i)*RV+d]);

          blocked_delta(z.delta_t.data(),z.delta.data(),m,RV,C,RV);
          for (int r=0; r<RV; ++r) {
            for (int d=0; d<D; d+=16) {
              const auto decayed=_mm512_mul_ps(
                  _mm512_loadu_ps(state+int64_t(r)*D+d),
                  _mm512_loadu_ps(tail+d));
              _mm512_storeu_ps(state+int64_t(r)*D+d,decayed);
            }
          }
          at::native::cpublas::brgemm(RV,D,C,C,D,D,true,
              z.delta_t.data(),wb,state);
        }
      }
      at::native::cpublas::brgemm_release();
    });
    if(profile_enabled)profile_rows.push_back({double(first_chunk),prep_end-prep_start,flow_stamp()-prep_end,double(prep_jobs.size()),double(row_jobs.size())});
    // Both parallel_for calls complete before the shared buffers are reused.
  }
  return {output,states};
}
} // namespace kda_cache_vecnorm_prefill

// Whole-head cost-aware scheduling candidate.
// Extracted mathematical body from kda_next::run; only task assignment changes.
// Include after the original global BF/D/helpers and focused Scratch definition,
// and after kda_cache_vecnorm_reference::flow_empty_output.
// No compilation/measurement performed by the authoring sub-agent.
// Plan cost: O(J log J + J log P) caller work; O(J+P) metadata.
// Equal-length/B1 cases are mandatory overhead/locality controls.
#include <algorithm>
#include <functional>
#include <queue>
#include <tuple>
#include <utility>
#include <vector>
namespace kda_cache_vecnorm_balanced {
using Result=std::tuple<at::Tensor,at::Tensor>;
Result run(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,const at::Tensor& g,const at::Tensor& beta,const at::Tensor& states,const at::Tensor& indices,const at::Tensor& cu,int64_t chunk,int64_t mode,int64_t tune){
 TORCH_CHECK(q.device().is_cpu() && k.device().is_cpu() && v.device().is_cpu() && g.device().is_cpu() && beta.device().is_cpu() && states.device().is_cpu() && indices.device().is_cpu() && cu.device().is_cpu() && q.scalar_type()==at::kBFloat16 && q.dim()==3 && q.size(2)==D && q.stride(2)==1,"q: CPU BF16 [T,H,128]");
 TORCH_CHECK(k.sizes()==q.sizes() && v.sizes()==q.sizes() && k.scalar_type()==at::kBFloat16 && v.scalar_type()==at::kBFloat16 && k.stride(2)==1 && v.stride(2)==1,"k/v shapes/dtypes");
 TORCH_CHECK(g.sizes()==q.sizes() && g.scalar_type()==at::kFloat && g.is_contiguous(),"g: contiguous float32 [T,H,128]");
 int64_t T=q.size(0),H=q.size(1),N=indices.numel(),pool=states.size(0);
 TORCH_CHECK(beta.dim()==2 && beta.size(0)==T && beta.size(1)==H && beta.scalar_type()==at::kFloat && beta.is_contiguous(),"beta: float32 [T,H]");
 TORCH_CHECK(states.dim()==4 && states.size(1)==H && states.size(2)==D && states.size(3)==D && states.scalar_type()==at::kFloat && states.is_contiguous(),"states: contiguous float32 [pool,H,V,K]");
 TORCH_CHECK(indices.dim()==1 && cu.dim()==1 && indices.scalar_type()==at::kInt && indices.is_contiguous() && cu.scalar_type()==at::kInt && cu.is_contiguous() && cu.numel()==N+1,"index/cu: int32");
 TORCH_CHECK(chunk==16 || chunk==32 || chunk==64 || chunk==128,"chunk16/32/64/128");TORCH_CHECK(mode>=0 && mode<=8,"mode0/1 vector coefficients BF16/FP32;2/3 recurrent;4/5 dense coefficients BF16/FP32");
 auto ip=indices.data_ptr<int32_t>(),cp=cu.data_ptr<int32_t>();
 TORCH_CHECK(cp[0]==0 && cp[N]==T,"cu covers T");
 for(int n=0;n<N;++n){TORCH_CHECK(ip[n]>=-1 && ip[n]<pool && cp[n]<=cp[n+1],"valid slots/cu");for(int j=0;j<n;++j)TORCH_CHECK(ip[n]<0 || ip[n]!=ip[j],"slots must be independent");}
 TORCH_CHECK(tune>=0 && tune<512,"low five tuning bits plus cache variant0..15");int cache_variant=int(tune>>5);tune&=31;
 auto output=kda_cache_vecnorm_reference::flow_empty_output(q,indices,cu);auto final=states;
 auto qp=q.data_ptr<BF>(),kp=k.data_ptr<BF>(),vp=v.data_ptr<BF>(),op=output.data_ptr<BF>();auto gp=g.data_ptr<float>(),bet=beta.data_ptr<float>(),sp=final.data_ptr<float>();
 int64_t qs=q.stride(0),qh=q.stride(1),ks=k.stride(0),kh=k.stride(1),vs=v.stride(0),vh=v.stride(1);
 KC_TRACE(N*H);

 // Caller-side LPT plan. Whole heads retain their causal chunk order;
 // only assignment/order across independent heads changes.
 struct WeightedHead { int64_t task, weight; };
 std::vector<WeightedHead> heads;
 heads.reserve(N*H);
 for(int64_t n=0;n<N;++n){
  const int64_t length=int64_t(cp[n+1])-cp[n];
  if(ip[n]<0 || length==0)continue;
  const int64_t weight=(length+chunk-1)/chunk;
  for(int64_t h=0;h<H;++h)heads.push_back({n*H+h,weight});
 }
 if(heads.empty())return {output,final};
 const int64_t P=std::min<int64_t>(std::max(1,at::get_num_threads()),heads.size());
 std::sort(heads.begin(),heads.end(),[](const WeightedHead&a,const WeightedHead&b){
  return a.weight!=b.weight ? a.weight>b.weight : a.task<b.task;
 });
 using LoadBin=std::pair<int64_t,int64_t>;
 std::priority_queue<LoadBin,std::vector<LoadBin>,std::greater<LoadBin>> lightest;
 std::vector<std::vector<int64_t>> bins(P);
 for(int64_t b=0;b<P;++b)lightest.push({0,b});
 for(const auto& head:heads){
  const auto bin=lightest.top();lightest.pop();
  bins[bin.second].push_back(head.task);
  lightest.push({bin.first+head.weight,bin.second});
 }
 std::vector<int64_t> order,offsets(P+1);
 order.reserve(heads.size());
 for(int64_t b=0;b<P;++b){
  offsets[b]=order.size();
  order.insert(order.end(),bins[b].begin(),bins[b].end());
 }
 offsets[P]=order.size();
 at::parallel_for(0,P,0,[&](int64_t lo,int64_t hi){
  KC_BEGIN();ScopedFTZ denormal_scope;
  bool short_only=mode==2,canonical_only=mode==8;
  if(mode==7){
   short_only=true;canonical_only=true;
   for(int64_t b=lo;b<hi;++b)for(int64_t pos=offsets[b];pos<offsets[b+1];++pos){
    const int64_t task=order[pos];const int64_t n=task/H;
    const int64_t length=int64_t(cp[n+1])-cp[n];
    short_only=short_only&&length<=16;
    canonical_only=canonical_only&&length>16;
   }
  }
  Scratch z(chunk,(tune&8)&&short_only,(tune&8)&&canonical_only,(cache_variant&8)&&canonical_only);KC_TICK(0);
  for(int64_t b=lo;b<hi;++b){
   for(int64_t pos=offsets[b];pos<offsets[b+1];++pos){
    const int64_t task=order[pos];

   int n=task/H,h=task%H;if(ip[n]<0)continue;int selected=(mode==7 ? (cp[n+1]-cp[n]<=16?2:8):mode);float* state=sp+(int64_t(ip[n])*H+h)*D*D;
   if(selected==2){
    for(int t=cp[n];t<cp[n+1];++t){
     norm_row_vecnorm(z.q.data(),z.k.data(),z.e.data(),qp+t*qs+h*qh,kp+t*ks+h*kh,gp+(int64_t(t)*H+h)*D);
     for(int value=0;value<D;++value){
      __m512 live[8];__m512 sum=_mm512_setzero_ps();
      for(int b=0;b<8;++b){live[b]=_mm512_mul_ps(_mm512_loadu_ps(state+value*D+b*16),_mm512_loadu_ps(z.e.data()+b*16));sum=_mm512_fmadd_ps(live[b],_mm512_loadu_ps(z.k.data()+b*16),sum);}
      float delta=(float(vp[t*vs+h*vh+value])-_mm512_reduce_add_ps(sum))*bet[t*H+h];sum=_mm512_setzero_ps();
      for(int b=0;b<8;++b){live[b]=_mm512_fmadd_ps(_mm512_loadu_ps(z.k.data()+b*16),_mm512_set1_ps(delta),live[b]);_mm512_storeu_ps(state+value*D+b*16,live[b]);sum=_mm512_fmadd_ps(live[b],_mm512_loadu_ps(z.q.data()+b*16),sum);}
      op[(int64_t(t)*H+h)*D+value]=BF(_mm512_reduce_add_ps(sum));
     }
    }
    continue;
   }
   if(selected!=8)for(int key=0;key<D;++key)for(int value=0;value<D;++value)z.s[key*D+value]=state[value*D+key];
   if(selected==6){
    for(int t=cp[n];t<cp[n+1];++t){
     norm_row_vecnorm(z.q.data(),z.k.data(),z.e.data(),qp+t*qs+h*qh,kp+t*ks+h*kh,gp+(int64_t(t)*H+h)*D);
     for(int d=0;d<D;++d)z.delta[d]=float(vp[t*vs+h*vh+d]);
     k3_kda_step(z.s.data(),z.inter.data(),z.q.data(),z.k.data(),z.delta.data(),z.e.data(),bet[t*H+h],D,D);
     for(int d=0;d<D;++d)op[(int64_t(t)*H+h)*D+d]=BF(z.inter[d]);
    }
    for(int v=0;v<D;++v)for(int d=0;d<D;++d)state[v*D+d]=z.s[d*D+v];
    continue;
   }
   if(selected==3){
    for(int t=cp[n];t<cp[n+1];++t){
     norm_row_vecnorm(z.q.data(),z.k.data(),z.e.data(),qp+t*qs+h*qh,kp+t*ks+h*kh,gp+(int64_t(t)*H+h)*D);
     for(int value=0;value<D;value+=16){
      __m512 pred=_mm512_setzero_ps();
      for(int key=0;key<D;++key)pred=_mm512_fmadd_ps(_mm512_loadu_ps(z.s.data()+key*D+value),_mm512_set1_ps(z.k[key]*z.e[key]),pred);
      alignas(64) float val[16];for(int a=0;a<16;++a)val[a]=float(vp[t*vs+h*vh+value+a]);
      __m512 delta=_mm512_mul_ps(_mm512_sub_ps(_mm512_load_ps(val),pred),_mm512_set1_ps(bet[t*H+h])),outv=_mm512_setzero_ps();
      for(int key=0;key<D;++key){auto s=_mm512_fmadd_ps(_mm512_set1_ps(z.k[key]),delta,_mm512_mul_ps(_mm512_loadu_ps(z.s.data()+key*D+value),_mm512_set1_ps(z.e[key])));_mm512_storeu_ps(z.s.data()+key*D+value,s);outv=_mm512_fmadd_ps(s,_mm512_set1_ps(z.q[key]),outv);}
      _mm512_store_ps(val,outv);for(int a=0;a<16;++a)op[(int64_t(t)*H+h)*D+value+a]=BF(val[a]);
     }
    }
   }else{
    bool canonical=selected==8;bool amx=selected==0 || selected==4 || canonical;bool dense=selected==4 || selected==5;int C=chunk;
    for(int start=cp[n];start<cp[n+1];start+=C){
     int m=std::min(C,cp[n+1]-start);KC_RESET();
     std::fill(z.coeff.begin(),z.coeff.end(),0.f);
     if((tune&16)&&canonical){std::fill(z.delta.begin()+m*D,z.delta.end(),0.f);}
     else{std::fill(z.delta.begin(),z.delta.end(),0.f);std::fill(z.a.begin(),z.a.end(),0.f);std::fill(z.kend.begin(),z.kend.end(),0.f);}
     KC_TICK(1);
     for(int i=0;i<m;++i){
      norm_row_vecnorm(z.q.data()+i*D,z.k.data()+i*D,z.e.data()+i*D,qp+(start+i)*qs+h*qh,kp+(start+i)*ks+h*kh,gp+(int64_t(start+i)*H+h)*D);
      if(dense)for(int d=0;d<D;++d)z.pfx[i*D+d]=gp[(int64_t(start+i)*H+h)*D+d]+(i?z.pfx[(i-1)*D+d]:0.f);
     }
     KC_TICK(2);
     // Incoming-state rows use inclusive channelwise decay. No positive exponents.
     alignas(64) float cumulative[D];std::fill(cumulative,cumulative+D,1.f);
     if(canonical&&(cache_variant&8))kc_incoming_bf16(z.rb.data(),z.q.data(),z.k.data(),z.e.data(),m,cumulative);else{
     for(int i=0;i<m;++i){
      if(dense)for(int d=0;d<D;d+=16)at::vec::Vectorized<float>::loadu(z.pfx.data()+i*D+d).exp().store(cumulative+d);
      for(int d=0;d<D;++d){if(!dense)cumulative[d]*=z.e[i*D+d];z.r[i*D+d]=z.k[i*D+d]*cumulative[d];z.r[(m+i)*D+d]=z.q[i*D+d]*cumulative[d];}
     }
     }
     KC_TICK(3);
     if(canonical){
      if(tune&1)blocked_state(z.bp.data(),state);else{
      // Incoming state read: pack canonical S[V,K] directly as VNNI S^T[K,V].
      alignas(64) int offsets[16];for(int lane=0;lane<16;++lane)offsets[lane]=lane*D;
      auto offv=_mm512_load_si512(offsets);
      for(int k0=0;k0<D;k0+=2)for(int v0=0;v0<D;v0+=16){
       auto a=(__m256i)_mm512_cvtneps_pbh(_mm512_i32gather_ps(offv,state+v0*D+k0,4));
       auto b=(__m256i)_mm512_cvtneps_pbh(_mm512_i32gather_ps(offv,state+v0*D+k0+1,4));
       auto lo=_mm256_unpacklo_epi16(a,b),hi=_mm256_unpackhi_epi16(a,b);
       _mm256_storeu_si256((__m256i*)(z.bp.data()+k0*D+2*v0),_mm256_permute2x128_si256(lo,hi,0x20));
       _mm256_storeu_si256((__m256i*)(z.bp.data()+k0*D+2*v0+16),_mm256_permute2x128_si256(lo,hi,0x31));
      }
      }
      if(!(cache_variant&8))for(int i=0;i<2*m;++i)for(int d=0;d<D;d+=16)_mm256_storeu_si256((__m256i*)(z.rb.data()+i*D+d),(__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(z.r.data()+i*D+d)));
      KC_TICK(4);
      at::native::cpublas::brgemm(2*m,D,D,D,D,D,false,z.rb.data(),z.bp.data(),z.inter.data());
      KC_TICK(5);
     }else mm(2*m,D,D,z.r.data(),D,z.s.data(),D,z.inter.data(),D,false,amx,z.rb.data(),z.bp.data());
     // Bounded safe-gate diagonal blocks: 16 rows, centered per key channel.
     // The K3 bound [-5,0] limits diagonal exponent span to 75 (< FP32/BF16 range).
     // Noncausal entries are discarded after dense products; recurrence remains causal.
     if(dense){
      constexpr int BLOCK=16;alignas(64) float scores[2*BLOCK*BLOCK];
      for(int i0=0;i0<m;i0+=BLOCK){
       int mi=std::min(BLOCK,m-i0),anchor=i0;
       constexpr float fixed_shift=37.5f; // depends only on gate bound and fixed tile size
       for(int i=0;i<mi;++i)for(int d=0;d<D;d+=16){
        auto decay=(at::vec::Vectorized<float>::loadu(z.pfx.data()+(i0+i)*D+d)-(at::vec::Vectorized<float>::loadu(z.pfx.data()+anchor*D+d)-at::vec::Vectorized<float>(fixed_shift))).exp();
        (at::vec::Vectorized<float>::loadu(z.q.data()+(i0+i)*D+d)*decay).store(z.r.data()+i*D+d);
        (at::vec::Vectorized<float>::loadu(z.k.data()+(i0+i)*D+d)*decay).store(z.r.data()+(mi+i)*D+d);
       }
       for(int j0=0;j0<=i0;j0+=BLOCK){
        int nj=std::min(BLOCK,m-j0);
        for(int j=0;j<nj;++j){
         alignas(64) float weighted[D];
         for(int d=0;d<D;d+=16){auto decay=(at::vec::Vectorized<float>::loadu(z.pfx.data()+anchor*D+d)-at::vec::Vectorized<float>(fixed_shift)-at::vec::Vectorized<float>::loadu(z.pfx.data()+(j0+j)*D+d)).exp();(at::vec::Vectorized<float>::loadu(z.k.data()+(j0+j)*D+d)*decay).store(weighted+d);}
         for(int d=0;d<D;++d)z.kend[d*C+j]=weighted[d];
        }
        for(int d=0;d<D;++d)for(int j=nj;j<BLOCK;++j)z.kend[d*C+j]=0.f;
        mm(2*mi,BLOCK,D,z.r.data(),D,z.kend.data(),C,scores,BLOCK,false,amx,z.rb.data(),z.bp.data());
        for(int i=0;i<mi;++i)for(int j=0;j<nj && j0+j<=i0+i;++j){z.coeff[(i0+i)*C+j0+j]=scores[i*BLOCK+j];if(j0+j<i0+i)z.a[(i0+i)*C+j0+j]=bet[(start+i0+i)*H+h]*scores[(mi+i)*BLOCK+j];}
       }
      }
     }else{
     if(cache_variant&4)kc_coeff_regs(z.coeff.data(),z.a.data(),z.q.data(),z.k.data(),z.e.data(),bet+int64_t(start)*H,m,C,H,h);else{
     // Stable within-chunk coefficients; channel products replace repeated exp calls.
     for(int i=0;i<m;++i){
      alignas(64) float decay[D];std::fill(decay,decay+D,1.f);
      for(int j=i;j>=0;--j){
       __m512 aq=_mm512_setzero_ps(),ak=_mm512_setzero_ps();
       for(int d=0;d<D;d+=16){auto ev=_mm512_load_ps(decay+d);if(j<i){ev=_mm512_mul_ps(ev,_mm512_loadu_ps(z.e.data()+(j+1)*D+d));_mm512_store_ps(decay+d,ev);}auto weighted=_mm512_mul_ps(ev,_mm512_loadu_ps(z.k.data()+j*D+d));aq=_mm512_fmadd_ps(_mm512_loadu_ps(z.q.data()+i*D+d),weighted,aq);ak=_mm512_fmadd_ps(_mm512_loadu_ps(z.k.data()+i*D+d),weighted,ak);}
       z.coeff[i*C+j]=_mm512_reduce_add_ps(aq);if(j<i)z.a[i*C+j]=bet[(start+i)*H+h]*_mm512_reduce_add_ps(ak);
      }
     }
     }
     }
     KC_TICK(6);
     // Current-row residency; panel outer loop limits reusable Delta bytes.
     if(cache_variant&3) {
      const BF* vv=vp+int64_t(start)*vs+h*vh;
      const float* bb=bet+int64_t(start)*H;
      switch(cache_variant&3){
       case 1:kc_solve_128(z.delta.data(),z.a.data(),z.inter.data(),vv,bb,m,C,vs,H,h);break;
       case 2:kc_solve_64(z.delta.data(),z.a.data(),z.inter.data(),vv,bb,m,C,vs,H,h);break;
       case 3:kc_solve_32(z.delta.data(),z.a.data(),z.inter.data(),vv,bb,m,C,vs,H,h);break;
      }
     }else{
     // L delta = beta*(v - incoming prediction), unit-lower-triangular L.
     for(int i=0;i<m;++i){
      for(int d=0;d<D;++d)z.delta[i*D+d]=bet[(start+i)*H+h]*(float(vp[(start+i)*vs+h*vh+d])-z.inter[i*D+d]);
      for(int j=0;j<i;++j)for(int d=0;d<D;d+=16){auto delta=_mm512_fnmadd_ps(_mm512_set1_ps(z.a[i*C+j]),_mm512_loadu_ps(z.delta.data()+j*D+d),_mm512_loadu_ps(z.delta.data()+i*D+d));_mm512_storeu_ps(z.delta.data()+i*D+d,delta);}
     }
     }
     KC_TICK(7);
     mm(m,D,C,z.coeff.data(),C,z.delta.data(),D,z.inter.data()+m*D,D,true,amx,z.ab.data(),z.bp.data());
     KC_TICK(8);
     for(int i=0;i<m;++i)for(int d=0;d<D;++d)op[(int64_t(start+i)*H+h)*D+d]=BF(z.inter[(m+i)*D+d]);
     KC_TICK(9);
     if(canonical){
      // Fused reverse decay scan and BF16/VNNI construction, no K_weighted FP32 matrix.
      if(tune&16){std::fill(z.bp.begin()+((m+1)/2)*2*D,z.bp.begin()+C*D,BF(0));if(!(tune&2))std::fill(z.kb.begin(),z.kb.end(),BF(0));}
      else{std::fill(z.bp.begin(),z.bp.end(),BF(0));std::fill(z.kb.begin(),z.kb.end(),BF(0));}
      alignas(64) float tail[D];std::fill(tail,tail+D,1.f);
      if(tune&4)paired_weight(z.bp.data(),z.k.data(),z.e.data(),m,D,tail);else{
      for(int j=m-1;j>=0;--j)for(int d=0;d<D;d+=16){
       auto w=_mm512_mul_ps(_mm512_loadu_ps(z.k.data()+j*D+d),_mm512_load_ps(tail+d));
       _mm512_store_ps(tail+d,_mm512_mul_ps(_mm512_load_ps(tail+d),_mm512_loadu_ps(z.e.data()+j*D+d)));
       if(j%2)_mm512_storeu_ps(z.kend.data()+d,w);
       else{
        auto a=(__m256i)_mm512_cvtneps_pbh(w);auto b=(__m256i)_mm512_cvtneps_pbh(j+1<m?_mm512_loadu_ps(z.kend.data()+d):_mm512_setzero_ps());
        auto lo=_mm256_unpacklo_epi16(a,b),hi=_mm256_unpackhi_epi16(a,b);
        _mm256_storeu_si256((__m256i*)(z.bp.data()+j*D+2*d),_mm256_permute2x128_si256(lo,hi,0x20));
        _mm256_storeu_si256((__m256i*)(z.bp.data()+j*D+2*d+16),_mm256_permute2x128_si256(lo,hi,0x31));
       }
      }
      }
      if(tune&2)blocked_delta(z.kb.data(),z.delta.data(),m,D,C,D);else{
      alignas(64) int offsets[16];for(int lane=0;lane<16;++lane)offsets[lane]=lane*D;auto offv=_mm512_load_si512(offsets);
      for(int value=0;value<D;++value)for(int j=0;j<m;j+=16){int count=std::min(16,m-j);__mmask16 mask=(1u<<count)-1;
       auto vals=_mm512_mask_i32gather_ps(_mm512_setzero_ps(),mask,offv,z.delta.data()+j*D+value,4);
       _mm256_storeu_si256((__m256i*)(z.kb.data()+value*C+j),(__m256i)_mm512_cvtneps_pbh(vals));
      }
      }
      KC_TICK(10);
      for(int value=0;value<D;++value)for(int d=0;d<D;d+=16)_mm512_storeu_ps(state+value*D+d,_mm512_mul_ps(_mm512_loadu_ps(state+value*D+d),_mm512_load_ps(tail+d)));
      KC_TICK(11);
      at::native::cpublas::brgemm(D,D,C,C,D,D,true,z.kb.data(),z.bp.data(),state);
      KC_TICK(12);
      continue;
     }
     // Outgoing state: channelwise decay plus one multirow delta update.
     alignas(64) float decay[D];std::fill(decay,decay+D,1.f);
     for(int j=m-1;j>=0;--j){
      if(dense)for(int d=0;d<D;d+=16)(at::vec::Vectorized<float>::loadu(z.pfx.data()+(m-1)*D+d)-at::vec::Vectorized<float>::loadu(z.pfx.data()+j*D+d)).exp().store(decay+d);
      for(int d=0;d<D;++d){if(!dense && j<m-1)decay[d]*=z.e[(j+1)*D+d];z.kend[d*C+j]=z.k[j*D+d]*decay[d];}
     }
     // Dense coefficient scratch occupied columns beyond a short tail.
     for(int d=0;d<D;++d)for(int j=m;j<C;++j)z.kend[d*C+j]=0.f;
     for(int d=0;d<D;++d)for(int value=0;value<D;++value)z.s[d*D+value]*=cumulative[d];
     mm(D,D,C,z.kend.data(),C,z.delta.data(),D,z.s.data(),D,true,amx,z.kb.data(),z.bp.data());
    }
    at::native::cpublas::brgemm_release();
   }
   if(selected!=8)for(int value=0;value<D;++value)for(int key=0;key<D;++key)state[value*D+key]=z.s[key*D+value];
   }
  }
 });
 return {output,final};
}

} // namespace kda_cache_vecnorm_balanced

namespace kda_cache_vecnorm_controls {
using Result=std::tuple<at::Tensor,at::Tensor>;
Result reference_output(const at::Tensor&q,const at::Tensor&k,const at::Tensor&v,const at::Tensor&g,const at::Tensor&beta,const at::Tensor&states,const at::Tensor&indices,const at::Tensor&cu,int64_t chunk,int64_t mode,int64_t tune,int64_t output_mode){
 TORCH_CHECK(output_mode>=0&&output_mode<=2,"output mode");
 kda_cache_vecnorm_reference::OutputScope scope(output_mode);
 return kda_cache_vecnorm_reference::run(q,k,v,g,beta,states,indices,cu,chunk,mode,tune);
}
struct PoolScope {bool old;PoolScope():old(kda_cache_vecnorm_decode::dedicated_executor){kda_cache_vecnorm_decode::dedicated_executor=true;}~PoolScope(){kda_cache_vecnorm_decode::dedicated_executor=old;}};
Result decode_pool(const at::Tensor&q,const at::Tensor&k,const at::Tensor&v,const at::Tensor&g,const at::Tensor&beta,const at::Tensor&states,const at::Tensor&indices,const at::Tensor&cu,int64_t rows,int64_t workers,int64_t style){
 PoolScope scope;return kda_cache_vecnorm_decode::decode(q,k,v,g,beta,states,indices,cu,rows,workers,style);
}
std::tuple<at::Tensor,at::Tensor,at::Tensor> prefill_profile(const at::Tensor&q,const at::Tensor&k,const at::Tensor&v,const at::Tensor&g,const at::Tensor&beta,const at::Tensor&states,const at::Tensor&indices,const at::Tensor&cu,int64_t chunk,int64_t window,int64_t rows,bool raw){
 kda_cache_vecnorm_prefill::profile_rows.clear();kda_cache_vecnorm_prefill::profile_enabled=true;kda_cache_vecnorm_prefill::raw_prepared=raw;
 double begin=kda_cache_vecnorm_prefill::flow_stamp();Result result;
 try{result=kda_cache_vecnorm_prefill::window_prefill(q,k,v,g,beta,states,indices,cu,chunk,window,rows);}
 catch(...){kda_cache_vecnorm_prefill::profile_enabled=false;kda_cache_vecnorm_prefill::raw_prepared=false;throw;}
 double wall=kda_cache_vecnorm_prefill::flow_stamp()-begin;kda_cache_vecnorm_prefill::profile_enabled=false;kda_cache_vecnorm_prefill::raw_prepared=false;
 auto metrics=at::zeros({int64_t(kda_cache_vecnorm_prefill::profile_rows.size()+1),5},q.options().dtype(at::kDouble));double* p=metrics.data_ptr<double>();p[0]=wall;
 for(size_t i=0;i<kda_cache_vecnorm_prefill::profile_rows.size();++i)for(int j=0;j<5;++j)p[(i+1)*5+j]=kda_cache_vecnorm_prefill::profile_rows[i][j];
 return {std::get<0>(result),std::get<1>(result),metrics};
}
struct PrepScope{bool old;PrepScope():old(kda_cache_vecnorm_prefill::raw_prepared){kda_cache_vecnorm_prefill::raw_prepared=true;}~PrepScope(){kda_cache_vecnorm_prefill::raw_prepared=old;}};
Result prefill_raw(const at::Tensor&q,const at::Tensor&k,const at::Tensor&v,const at::Tensor&g,const at::Tensor&beta,const at::Tensor&states,const at::Tensor&indices,const at::Tensor&cu,int64_t chunk,int64_t window,int64_t rows){
 PrepScope scope;return kda_cache_vecnorm_prefill::window_prefill(q,k,v,g,beta,states,indices,cu,chunk,window,rows);
}
at::Tensor mapping(int64_t workers){
 TORCH_CHECK(workers>=1&&workers<=96,"worker mapping");
 auto result=at::zeros({workers,8},at::TensorOptions().dtype(at::kLong));auto p=result.data_ptr<int64_t>();
 kda_cache_vecnorm_decode::run_tasks(workers,workers,[&](int64_t j){cpu_set_t mask;CPU_ZERO(&mask);sched_getaffinity(0,sizeof(mask),&mask);p[j*8]=sched_getcpu();p[j*8+1]=CPU_COUNT(&mask);p[j*8+2]=omp_get_num_threads();});
 return result;
}
}

// Experimental C32 intra-head cooperative prefill. Appended to the frozen
// vector-normalized kda_cache source; production routing stays unchanged.
#include <atomic>
#include <numeric>

namespace kda_cw16 {
constexpr int C=16;
using Result=std::tuple<at::Tensor,at::Tensor>;
using FullResult=std::tuple<at::Tensor,at::Tensor,at::Tensor>;

struct alignas(64) Prepared {
  BF rb[2*C*D];
  BF coeff[C*C];
  float a[C*C];
  BF wb[C*D];
  alignas(64) float tail[D];
};
static_assert(sizeof(Prepared)%64==0);

#ifdef AMX_KDA_SCRATCH_AUDIT
std::atomic<int64_t> scratch_growths{0};
#endif
inline void scratch_grew(int64_t count=1) {
#ifdef AMX_KDA_SCRATCH_AUDIT
  scratch_growths.fetch_add(count,std::memory_order_relaxed);
#endif
}
struct Workspace {
  std::unique_ptr<Prepared[]> buffers;
  size_t capacity=0;
  void ensure(size_t count) {
    if(count>capacity) { buffers.reset(new Prepared[count]); capacity=count; scratch_grew(); }
  }
  Prepared* data() { return buffers.get(); }
};
// C is fixed. Keep one RowWork for each supported RV so alternating pv
// does not resize scratch or reinterpret stale leading dimensions.
struct WorkerScratch {
  kda_cache_vecnorm_prefill::PrepWork prep{C};
  std::array<std::unique_ptr<kda_cache_vecnorm_prefill::RowWork>,3> rows;
  Workspace private_prepared;
  WorkerScratch() { scratch_grew(4); }
  kda_cache_vecnorm_prefill::RowWork& row_work(int RV) {
    const int slot=RV==128?0:(RV==64?1:2);
    if(!rows[slot]) {
      rows[slot]=std::make_unique<kda_cache_vecnorm_prefill::RowWork>(C,RV);
      scratch_grew(6); // RowWork object plus its five vector buffers.
    }
    return *rows[slot];
  }
};
thread_local WorkerScratch reusable_worker;

struct alignas(64) TeamBarrier {
  std::atomic<int> arrived{0}, generation{0};
  void wait(int participants,double* waited_ns) {
    const double start=waited_ns?kda_cache_vecnorm_prefill::flow_stamp():0;
    const int seen=generation.load(std::memory_order_acquire);
    if(arrived.fetch_add(1,std::memory_order_acq_rel)==participants-1) {
      arrived.store(0,std::memory_order_relaxed);
      generation.store(seen+1,std::memory_order_release);
    } else {
      while(generation.load(std::memory_order_acquire)==seen) _mm_pause();
    }
    if(waited_ns)*waited_ns+=kda_cache_vecnorm_prefill::flow_stamp()-start;
  }
};

struct CallScratch {
  Workspace prepared;
  std::vector<int64_t> chunks;
  std::vector<int> cpus,domain,team_of,rank_of,order;
  std::unique_ptr<TeamBarrier[]> barriers;
  int barrier_capacity=0;
  template<class T> void resize(std::vector<T>& v,size_t count) {
    if(v.capacity()<count) { v.reserve(count); scratch_grew(); }
    v.resize(count);
  }
  void workers(int P,int pv,int scope) {
    resize(cpus,P);resize(domain,P);resize(team_of,P);resize(rank_of,P);resize(order,P);
    std::fill(cpus.begin(),cpus.end(),-1);
    std::fill(domain.begin(),domain.end(),-1);
    std::fill(team_of.begin(),team_of.end(),-1);
    std::fill(rank_of.begin(),rank_of.end(),-1);
    if(scope==0) {
      const int teams=P/pv;
      if(teams>barrier_capacity) {
        barriers.reset(new TeamBarrier[teams]);barrier_capacity=teams;scratch_grew();
      }
      // Previous call has left its synchronous OpenMP region before reset.
      for(int t=0;t<teams;++t) {
        barriers[t].arrived.store(0,std::memory_order_relaxed);
        barriers[t].generation.store(0,std::memory_order_relaxed);
      }
    }
  }
};
thread_local CallScratch reusable_call;

inline void prepare(Prepared& dst,kda_cache_vecnorm_prefill::PrepWork& z,
                    const BF* qp,const BF* kp,const float* gp,const float* bet,
                    int64_t start,int m,int h,int64_t H,int64_t qs,int64_t qh,
                    int64_t ks,int64_t kh) {
  for(int i=0;i<m;++i)
    norm_row_vecnorm(z.q.data()+int64_t(i)*D,z.k.data()+int64_t(i)*D,
                     z.alpha.data()+int64_t(i)*D,
                     qp+(start+i)*qs+h*qh,kp+(start+i)*ks+h*kh,
                     gp+((start+i)*H+h)*D);
  alignas(64) float cumulative[D];
  std::fill(cumulative,cumulative+D,1.f);
  kc_incoming_bf16(dst.rb,z.q.data(),z.k.data(),z.alpha.data(),m,cumulative);
  std::fill(z.coeff.begin(),z.coeff.end(),0.f);
  kc_coeff_regs(z.coeff.data(),dst.a,z.q.data(),z.k.data(),z.alpha.data(),
                bet+start*H,m,C,H,h);
  for(int p=0;p<C*C;p+=16)
    _mm256_storeu_si256((__m256i*)(dst.coeff+p),
      (__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(z.coeff.data()+p)));
  std::fill(dst.tail,dst.tail+D,1.f);
  paired_weight(dst.wb,z.k.data(),z.alpha.data(),m,D,dst.tail);
  const int padded_pairs=((m+1)/2)*2;
  std::fill(dst.wb+int64_t(padded_pairs)*D,dst.wb+int64_t(C)*D,BF(0));
}

inline void solve32(float* delta,const float* a,const float* inter,
                    const BF* v,const float* beta,int m,int64_t vs,int64_t H,int h) {
  for(int i=0;i<m;++i) {
    const auto b=_mm512_set1_ps(beta[int64_t(i)*H+h]);
    __m512 x0=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs),
                                               _mm512_loadu_ps(inter+i*32)));
    __m512 x1=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs+16),
                                               _mm512_loadu_ps(inter+i*32+16)));
    for(int j=0;j<i;++j) {
      const auto c=_mm512_set1_ps(a[i*C+j]);
      x0=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*32),x0);
      x1=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*32+16),x1);
    }
    _mm512_storeu_ps(delta+i*32,x0);
    _mm512_storeu_ps(delta+i*32+16,x1);
  }
}
inline void solve64(float* delta,const float* a,const float* inter,
                    const BF* v,const float* beta,int m,int64_t vs,int64_t H,int h) {
  for(int i=0;i<m;++i) {
    const auto b=_mm512_set1_ps(beta[int64_t(i)*H+h]);
    __m512 x0=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs),
                                               _mm512_loadu_ps(inter+i*64)));
    __m512 x1=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs+16),
                                               _mm512_loadu_ps(inter+i*64+16)));
    __m512 x2=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs+32),
                                               _mm512_loadu_ps(inter+i*64+32)));
    __m512 x3=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs+48),
                                               _mm512_loadu_ps(inter+i*64+48)));
    for(int j=0;j<i;++j) {
      const auto c=_mm512_set1_ps(a[i*C+j]);
      x0=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*64),x0);
      x1=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*64+16),x1);
      x2=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*64+32),x2);
      x3=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*64+48),x3);
    }
    _mm512_storeu_ps(delta+i*64,x0);
    _mm512_storeu_ps(delta+i*64+16,x1);
    _mm512_storeu_ps(delta+i*64+32,x2);
    _mm512_storeu_ps(delta+i*64+48,x3);
  }
}


struct ConsumeStats {
  double phase[2][9]{};
  int64_t count[2]{};
};
// Conditioning is outside the per-phase timers, and changes no tensor values.
// clflush is an artificial memory-cold intervention, not production behavior.
inline void condition_state(float* state,int RV,int mode) {
  if(mode==1) {
    for(int64_t x=0;x<int64_t(RV)*D;x+=16)_mm_clflush(state+x);
    _mm_mfence();
  } else if(mode==2) {
    __m512 sum=_mm512_setzero_ps();
    for(int64_t x=0;x<int64_t(RV)*D;x+=16)
      sum=_mm512_add_ps(sum,_mm512_loadu_ps(state+x));
    volatile float sink=_mm512_reduce_add_ps(sum);(void)sink;
    asm volatile("" : : "r"(state) : "memory");
  }
}

inline void consume(const Prepared& p,kda_cache_vecnorm_prefill::RowWork& z,
                    BF* op,float* state,const BF* vp,const float* bet,
                    int64_t start,int m,int h,int v0,int RV,int64_t H,
                    int64_t vs,int64_t vh,ConsumeStats* observe,int bucket,int cache_mode) {
  condition_state(state,RV,cache_mode);
  double last=observe?kda_cache_vecnorm_prefill::flow_stamp():0;
  auto mark=[&](int p) { if(observe) { const double now=kda_cache_vecnorm_prefill::flow_stamp(); observe->phase[bucket][p]+=now-last;last=now; } };
  if(observe)++observe->count[bucket];
  kda_cache_vecnorm_prefill::pack_state_rows(z.state_b.data(),state,RV);
  mark(0);
  at::native::cpublas::brgemm(2*m,RV,D,D,RV,RV,false,
      p.rb,z.state_b.data(),z.inter.data());
  mark(1);
  const BF* values=vp+start*vs+h*vh+v0;
  const float* beta=bet+start*H;
  if(RV==128)
    kc_solve_128(z.delta.data(),p.a,z.inter.data(),values,beta,m,C,vs,H,h);
  else if(RV==64)solve64(z.delta.data(),p.a,z.inter.data(),values,beta,m,vs,H,h);
  else solve32(z.delta.data(),p.a,z.inter.data(),values,beta,m,vs,H,h);
  std::fill(z.delta.begin()+int64_t(m)*RV,z.delta.end(),0.f);
  mark(2);
  pack_b(z.delta_b.data(),z.delta.data(),C,RV,RV);
  mark(3);
  at::native::cpublas::brgemm(m,RV,C,C,RV,RV,true,
      p.coeff,z.delta_b.data(),z.inter.data()+int64_t(m)*RV);
  mark(4);
  for(int i=0;i<m;++i)for(int d=0;d<RV;d+=16)
    _mm256_storeu_si256((__m256i*)(op+((start+i)*H+h)*D+v0+d),
      (__m256i)_mm512_cvtneps_pbh(
        _mm512_loadu_ps(z.inter.data()+int64_t(m+i)*RV+d)));
  mark(5);
  blocked_delta(z.delta_t.data(),z.delta.data(),m,RV,C,RV);
  mark(6);
  for(int r=0;r<RV;++r)for(int d=0;d<D;d+=16)
    _mm512_storeu_ps(state+int64_t(r)*D+d,
      _mm512_mul_ps(_mm512_loadu_ps(state+int64_t(r)*D+d),
                    _mm512_load_ps(p.tail+d)));
  mark(7);
  at::native::cpublas::brgemm(RV,D,C,C,D,D,true,z.delta_t.data(),p.wb,state);
  mark(8);
}

// scope: 0=domain-paired team, 1=global. prep_mode: 0=shared, 1=private W1, 2=private window.
// Instrumentation is a separate entrypoint, never used in latency comparisons.
FullResult execute(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
                   const at::Tensor& g,const at::Tensor& beta,const at::Tensor& states,
                   const at::Tensor& indices,const at::Tensor& cu,
                   int64_t chunk,int64_t pv,int64_t window,int64_t scope,
                   int64_t prep_mode,int64_t output_mode,bool reuse_workspace,
                   bool profile,int64_t cache_mode) {
  TORCH_CHECK(q.device().is_cpu()&&k.device().is_cpu()&&v.device().is_cpu()&&
              g.device().is_cpu()&&beta.device().is_cpu()&&states.device().is_cpu()&&
              indices.device().is_cpu()&&cu.device().is_cpu(),"CPU tensors required");
  TORCH_CHECK(q.scalar_type()==at::kBFloat16&&q.dim()==3&&q.size(2)==D&&q.stride(2)==1&&
              k.sizes()==q.sizes()&&v.sizes()==q.sizes()&&
              k.scalar_type()==at::kBFloat16&&v.scalar_type()==at::kBFloat16&&
              k.stride(2)==1&&v.stride(2)==1,"q/k/v BF16 [T,H,128]");
  const int64_t T=q.size(0),H=q.size(1),N=indices.numel();
  TORCH_CHECK(g.sizes()==q.sizes()&&g.scalar_type()==at::kFloat&&g.is_contiguous()&&
              beta.scalar_type()==at::kFloat&&beta.dim()==2&&beta.size(0)==T&&beta.size(1)==H&&
              beta.is_contiguous(),"g/beta FP32 contiguous");
  TORCH_CHECK(states.scalar_type()==at::kFloat&&states.dim()==4&&
              states.size(1)==H&&states.size(2)==D&&states.size(3)==D&&
              states.is_contiguous(),"state FP32 [slot,H,128,128]");
  TORCH_CHECK(indices.scalar_type()==at::kInt&&indices.is_contiguous()&&
              cu.scalar_type()==at::kInt&&cu.is_contiguous()&&cu.numel()==N+1,
              "indices/cu int32");
  TORCH_CHECK(chunk==C&&(pv==1||pv==2||pv==4)&&window>=1&&window<=16&&
              (scope==0||scope==1)&&(prep_mode>=0&&prep_mode<=2)&&
              (scope==0||prep_mode==0)&&(prep_mode!=1||window==1)&&
              output_mode>=0&&output_mode<=2&&cache_mode>=0&&cache_mode<=2,"C32, pv1/2/4, valid window/scope/prep/output");
  const auto* ip=indices.data_ptr<int32_t>();
  const auto* cp=cu.data_ptr<int32_t>();
  TORCH_CHECK(cp[0]==0&&cp[N]==T,"cu covers tokens");
  CallScratch local_call;
  CallScratch& call=reuse_workspace?reusable_call:local_call;
  call.resize(call.chunks,N);
  auto& chunks=call.chunks;
  int64_t max_chunks=0;
  for(int64_t n=0;n<N;++n) {
    TORCH_CHECK(ip[n]>=-1&&ip[n]<states.size(0)&&cp[n]>=0&&cp[n]<=cp[n+1],
                "valid slots/cu");
    for(int64_t j=0;j<n;++j)
      TORCH_CHECK(ip[n]<0||ip[n]!=ip[j],"duplicate live slot");
    chunks[n]=ip[n]<0?0:(int64_t(cp[n+1])-cp[n]+C-1)/C;
    max_chunks=std::max(max_chunks,chunks[n]);
  }
  kda_cache_vecnorm_reference::OutputScope output_scope{int(output_mode)};
  auto output=kda_cache_vecnorm_reference::flow_empty_output(q,indices,cu);
  int P=at::get_num_threads();
  TORCH_CHECK(P>=pv,"worker count below pv");
  at::Tensor metrics=profile?at::zeros({P,29},q.options().dtype(at::kDouble)):at::Tensor();
  if(max_chunks==0||H==0)return {output,states,metrics};

  const BF* qp=q.data_ptr<BF>();const BF* kp=k.data_ptr<BF>();
  const BF* vp=v.data_ptr<BF>();const float* gp=g.data_ptr<float>();
  const float* bet=beta.data_ptr<float>();float* sp=states.data_ptr<float>();
  BF* op=output.data_ptr<BF>();
  const int64_t qs=q.stride(0),qh=q.stride(1),ks=k.stride(0),kh=k.stride(1);
  const int64_t vs=v.stride(0),vh=v.stride(1);
  const int RV=D/int(pv),W=int(window);
  const int64_t heads=N*H;
  const int64_t max_slots=scope==0?(P/int(pv))*2*W:heads*2*W;
  auto& ws=call.prepared;
  if(prep_mode==0)ws.ensure(max_slots);
  call.workers(P,int(pv),int(scope));
  auto& cpus=call.cpus;auto& domain=call.domain;
  auto& team_of=call.team_of;auto& rank_of=call.rank_of;auto& order=call.order;
  auto& barriers=call.barriers;
  int actual_workers=0,team_count=0;

#pragma omp parallel num_threads(P)
  {
    const int tid=omp_get_thread_num();
    const int actual=omp_get_num_threads();
    const int cpu=sched_getcpu();
    cpus[tid]=cpu;domain[tid]=cpu>=0&&cpu<120?cpu/40:cpu;
#pragma omp barrier
#pragma omp single
    {
      actual_workers=actual;
      if(scope==0) {
        std::iota(order.begin(),order.begin()+actual,0);
        std::sort(order.begin(),order.begin()+actual,[&](int a,int b){
          if(domain[a]!=domain[b])return domain[a]<domain[b];
          return cpus[a]<cpus[b];
        });
        team_count=actual/int(pv);
        for(int i=0;i<team_count*pv;++i) {
          team_of[order[i]]=i/int(pv);
          rank_of[order[i]]=i%int(pv);
        }
      }
    }
    ScopedFTZ denormal_scope;
    std::unique_ptr<WorkerScratch> local_worker;
    if(!reuse_workspace)local_worker=std::make_unique<WorkerScratch>();
    WorkerScratch& scratch=reuse_workspace?reusable_worker:*local_worker;
    auto& prep=scratch.prep;
    auto& rows=scratch.row_work(RV);
    if(prep_mode!=0)scratch.private_prepared.ensure(prep_mode==1?1:W);
    Prepared* private_prep=scratch.private_prepared.data();
    Prepared* private_window=scratch.private_prepared.data();
    double prep_ns=0,consume_ns=0,wait_ns=0;
    ConsumeStats consume_stats;
    const double loop_start=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
    if(scope==0&&team_of[tid]>=0) {
      const int team=team_of[tid],rank=rank_of[tid];
      for(int64_t task=team;task<heads;task+=team_count) {
        const int64_t n=task/H;const int h=int(task%H);
        if(chunks[n]==0)continue;
        const int64_t total=chunks[n];
        float* state=sp+(int64_t(ip[n])*H+h)*D*D+int64_t(rank*RV)*D;
        if(prep_mode==1) {
          for(int64_t c=0;c<total;++c) {
            const int64_t start=int64_t(cp[n])+c*C;
            const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
            const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
            prepare(*private_prep,prep,qp,kp,gp,bet,start,m,h,H,qs,qh,ks,kh);
            if(profile)prep_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            const double t1=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
            consume(*private_prep,rows,op,state,vp,bet,start,m,h,rank*RV,RV,H,vs,vh,profile?&consume_stats:nullptr,0,int(cache_mode));
            if(profile)consume_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t1;
          }
        } else if(prep_mode==2) {
          // Private window: duplicate preparation, then consume in time order.
          for(int64_t first=0;first<total;first+=W) {
            const int wc=int(std::min<int64_t>(W,total-first));
            for(int c=0;c<wc;++c) {
              const int64_t start=int64_t(cp[n])+(first+c)*C;
              const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
              const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
              prepare(private_window[c],prep,qp,kp,gp,bet,start,m,h,H,qs,qh,ks,kh);
              if(profile)prep_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            }
            for(int c=0;c<wc;++c) {
              const int64_t start=int64_t(cp[n])+(first+c)*C;
              const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
              const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
              consume(private_window[c],rows,op,state,vp,bet,start,m,h,rank*RV,RV,H,vs,vh,profile?&consume_stats:nullptr,c==0?0:1,int(cache_mode));
              if(profile)consume_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            }
          }
        } else {
          for(int64_t first=0;first<total;first+=W) {
            const int wc=int(std::min<int64_t>(W,total-first));
            const int slot=int((first/W)&1);
            for(int c=rank;c<wc;c+=pv) {
              const int64_t start=int64_t(cp[n])+(first+c)*C;
              const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
              const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
              prepare(ws.data()[(team*2+slot)*W+c],prep,qp,kp,gp,bet,
                      start,m,h,H,qs,qh,ks,kh);
              if(profile)prep_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            }
            barriers[team].wait(int(pv),profile?&wait_ns:nullptr);
            for(int c=0;c<wc;++c) {
              const int64_t start=int64_t(cp[n])+(first+c)*C;
              const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
              const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
              consume(ws.data()[(team*2+slot)*W+c],rows,op,state,
                      vp,bet,start,m,h,rank*RV,RV,H,vs,vh,profile?&consume_stats:nullptr,c==0?0:1,int(cache_mode));
              if(profile)consume_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            }
          }
          // Both ranks finish this head before its buffers serve another head.
          barriers[team].wait(int(pv),profile?&wait_ns:nullptr);
        }
      }
    } else if(scope==1) {
      for(int64_t first=0;first<max_chunks;first+=W) {
        const int slot=int((first/W)&1);
        for(int64_t job=tid;job<heads*W;job+=actual) {
          const int64_t task=job/W;const int c=int(job%W);
          const int64_t n=task/H;const int h=int(task%H);
          if(first+c>=chunks[n])continue;
          const int64_t start=int64_t(cp[n])+(first+c)*C;
          const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
          const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
          prepare(ws.data()[(task*2+slot)*W+c],prep,qp,kp,gp,bet,
                  start,m,h,H,qs,qh,ks,kh);
          if(profile)prep_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
        }
        const double wb=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
#pragma omp barrier
        if(profile)wait_ns+=kda_cache_vecnorm_prefill::flow_stamp()-wb;
        for(int64_t job=tid;job<heads*pv;job+=actual) {
          const int64_t task=job/pv;const int rank=int(job%pv);
          const int64_t n=task/H;const int h=int(task%H);
          if(first>=chunks[n])continue;
          float* state=sp+(int64_t(ip[n])*H+h)*D*D+int64_t(rank*RV)*D;
          const int wc=int(std::min<int64_t>(W,chunks[n]-first));
          for(int c=0;c<wc;++c) {
            const int64_t start=int64_t(cp[n])+(first+c)*C;
            const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
            const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
            consume(ws.data()[(task*2+slot)*W+c],rows,op,state,
                    vp,bet,start,m,h,rank*RV,RV,H,vs,vh,profile?&consume_stats:nullptr,c==0?0:1,int(cache_mode));
            if(profile)consume_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
          }
        }
      }
    }
    at::native::cpublas::brgemm_release();
    if(profile) {
      double* row=metrics.data_ptr<double>()+tid*29;
      cpu_set_t affinity;CPU_ZERO(&affinity);sched_getaffinity(0,sizeof(affinity),&affinity);
      row[0]=cpu;row[1]=domain[tid];row[2]=team_of[tid];row[3]=rank_of[tid];
      row[4]=prep_ns*1e-6;row[5]=consume_ns*1e-6;row[6]=wait_ns*1e-6;
      row[7]=(kda_cache_vecnorm_prefill::flow_stamp()-loop_start)*1e-6;
      row[8]=CPU_COUNT(&affinity);
      for(int b=0;b<2;++b) { row[9+b*10]=consume_stats.count[b];
        for(int p=0;p<9;++p)row[10+b*10+p]=consume_stats.phase[b][p]*1e-6; }
    }
  }
  TORCH_CHECK(actual_workers==P,"OpenMP worker count differs from PyTorch thread budget");
  return {output,states,metrics};
}
Result prefill(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
               const at::Tensor& g,const at::Tensor& beta,const at::Tensor& states,
               const at::Tensor& indices,const at::Tensor& cu,
               int64_t chunk,int64_t pv,int64_t window,int64_t scope,
               int64_t prep_mode,int64_t output_mode,bool reuse_workspace,int64_t cache_mode) {
  auto r=execute(q,k,v,g,beta,states,indices,cu,
                 chunk,pv,window,scope,prep_mode,output_mode,reuse_workspace,false,cache_mode);
  return {std::get<0>(r),std::get<1>(r)};
}
FullResult profile_prefill(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
                           const at::Tensor& g,const at::Tensor& beta,const at::Tensor& states,
                           const at::Tensor& indices,const at::Tensor& cu,
                           int64_t chunk,int64_t pv,int64_t window,int64_t scope,
                           int64_t prep_mode,int64_t output_mode,bool reuse_workspace,int64_t cache_mode) {
  return execute(q,k,v,g,beta,states,indices,cu,
                 chunk,pv,window,scope,prep_mode,output_mode,reuse_workspace,true,cache_mode);
}
} // namespace kda_cw16
TORCH_LIBRARY(kda_cw16,m) {
  m.def("prefill(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor indices, Tensor cu, int chunk, int pv, int window, int scope, int prep_mode, int output_mode, bool reuse_workspace, int cache_mode) -> (Tensor, Tensor(a!))");
  m.def("profile_prefill(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor indices, Tensor cu, int chunk, int pv, int window, int scope, int prep_mode, int output_mode, bool reuse_workspace, int cache_mode) -> (Tensor, Tensor(a!), Tensor)");
}
TORCH_LIBRARY_IMPL(kda_cw16,CPU,m) {
  m.impl("prefill",kda_cw16::prefill);
  m.impl("profile_prefill",kda_cw16::profile_prefill);
}

namespace kda_cw16 {
int64_t growth() { return scratch_growths.load(std::memory_order_relaxed); }
int64_t prepared_bytes() { return sizeof(Prepared); }
}
TORCH_LIBRARY_FRAGMENT(kda_cw16,m) {
 m.def("growth() -> int");m.impl("growth",kda_cw16::growth);
 m.def("prepared_bytes() -> int");m.impl("prepared_bytes",kda_cw16::prepared_bytes);
}

// Experimental C32 intra-head cooperative prefill. Appended to the frozen
// vector-normalized kda_cache source; production routing stays unchanged.
#include <atomic>
#include <numeric>

namespace kda_cw32 {
constexpr int C=32;
using Result=std::tuple<at::Tensor,at::Tensor>;
using FullResult=std::tuple<at::Tensor,at::Tensor,at::Tensor>;

struct alignas(64) Prepared {
  BF rb[2*C*D];
  BF coeff[C*C];
  float a[C*C];
  BF wb[C*D];
  alignas(64) float tail[D];
};
static_assert(sizeof(Prepared)%64==0);

#ifdef AMX_KDA_SCRATCH_AUDIT
std::atomic<int64_t> scratch_growths{0};
#endif
inline void scratch_grew(int64_t count=1) {
#ifdef AMX_KDA_SCRATCH_AUDIT
  scratch_growths.fetch_add(count,std::memory_order_relaxed);
#endif
}
struct Workspace {
  std::unique_ptr<Prepared[]> buffers;
  size_t capacity=0;
  void ensure(size_t count) {
    if(count>capacity) { buffers.reset(new Prepared[count]); capacity=count; scratch_grew(); }
  }
  Prepared* data() { return buffers.get(); }
};
// C is fixed. Keep one RowWork for each supported RV so alternating pv
// does not resize scratch or reinterpret stale leading dimensions.
struct WorkerScratch {
  kda_cache_vecnorm_prefill::PrepWork prep{C};
  std::array<std::unique_ptr<kda_cache_vecnorm_prefill::RowWork>,3> rows;
  Workspace private_prepared;
  WorkerScratch() { scratch_grew(4); }
  kda_cache_vecnorm_prefill::RowWork& row_work(int RV) {
    const int slot=RV==128?0:(RV==64?1:2);
    if(!rows[slot]) {
      rows[slot]=std::make_unique<kda_cache_vecnorm_prefill::RowWork>(C,RV);
      scratch_grew(6); // RowWork object plus its five vector buffers.
    }
    return *rows[slot];
  }
};
thread_local WorkerScratch reusable_worker;

struct alignas(64) TeamBarrier {
  std::atomic<int> arrived{0}, generation{0};
  void wait(int participants,double* waited_ns) {
    const double start=waited_ns?kda_cache_vecnorm_prefill::flow_stamp():0;
    const int seen=generation.load(std::memory_order_acquire);
    if(arrived.fetch_add(1,std::memory_order_acq_rel)==participants-1) {
      arrived.store(0,std::memory_order_relaxed);
      generation.store(seen+1,std::memory_order_release);
    } else {
      while(generation.load(std::memory_order_acquire)==seen) _mm_pause();
    }
    if(waited_ns)*waited_ns+=kda_cache_vecnorm_prefill::flow_stamp()-start;
  }
};

struct CallScratch {
  Workspace prepared;
  std::vector<int64_t> chunks;
  std::vector<int> cpus,domain,team_of,rank_of,order;
  std::unique_ptr<TeamBarrier[]> barriers;
  int barrier_capacity=0;
  template<class T> void resize(std::vector<T>& v,size_t count) {
    if(v.capacity()<count) { v.reserve(count); scratch_grew(); }
    v.resize(count);
  }
  void workers(int P,int pv,int scope) {
    resize(cpus,P);resize(domain,P);resize(team_of,P);resize(rank_of,P);resize(order,P);
    std::fill(cpus.begin(),cpus.end(),-1);
    std::fill(domain.begin(),domain.end(),-1);
    std::fill(team_of.begin(),team_of.end(),-1);
    std::fill(rank_of.begin(),rank_of.end(),-1);
    if(scope==0) {
      const int teams=P/pv;
      if(teams>barrier_capacity) {
        barriers.reset(new TeamBarrier[teams]);barrier_capacity=teams;scratch_grew();
      }
      // Previous call has left its synchronous OpenMP region before reset.
      for(int t=0;t<teams;++t) {
        barriers[t].arrived.store(0,std::memory_order_relaxed);
        barriers[t].generation.store(0,std::memory_order_relaxed);
      }
    }
  }
};
thread_local CallScratch reusable_call;

inline void prepare(Prepared& dst,kda_cache_vecnorm_prefill::PrepWork& z,
                    const BF* qp,const BF* kp,const float* gp,const float* bet,
                    int64_t start,int m,int h,int64_t H,int64_t qs,int64_t qh,
                    int64_t ks,int64_t kh) {
  for(int i=0;i<m;++i)
    norm_row_vecnorm(z.q.data()+int64_t(i)*D,z.k.data()+int64_t(i)*D,
                     z.alpha.data()+int64_t(i)*D,
                     qp+(start+i)*qs+h*qh,kp+(start+i)*ks+h*kh,
                     gp+((start+i)*H+h)*D);
  alignas(64) float cumulative[D];
  std::fill(cumulative,cumulative+D,1.f);
  kc_incoming_bf16(dst.rb,z.q.data(),z.k.data(),z.alpha.data(),m,cumulative);
  std::fill(z.coeff.begin(),z.coeff.end(),0.f);
  kc_coeff_regs(z.coeff.data(),dst.a,z.q.data(),z.k.data(),z.alpha.data(),
                bet+start*H,m,C,H,h);
  for(int p=0;p<C*C;p+=16)
    _mm256_storeu_si256((__m256i*)(dst.coeff+p),
      (__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(z.coeff.data()+p)));
  std::fill(dst.tail,dst.tail+D,1.f);
  paired_weight(dst.wb,z.k.data(),z.alpha.data(),m,D,dst.tail);
  const int padded_pairs=((m+1)/2)*2;
  std::fill(dst.wb+int64_t(padded_pairs)*D,dst.wb+int64_t(C)*D,BF(0));
}

inline void solve32(float* delta,const float* a,const float* inter,
                    const BF* v,const float* beta,int m,int64_t vs,int64_t H,int h) {
  for(int i=0;i<m;++i) {
    const auto b=_mm512_set1_ps(beta[int64_t(i)*H+h]);
    __m512 x0=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs),
                                               _mm512_loadu_ps(inter+i*32)));
    __m512 x1=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs+16),
                                               _mm512_loadu_ps(inter+i*32+16)));
    for(int j=0;j<i;++j) {
      const auto c=_mm512_set1_ps(a[i*C+j]);
      x0=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*32),x0);
      x1=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*32+16),x1);
    }
    _mm512_storeu_ps(delta+i*32,x0);
    _mm512_storeu_ps(delta+i*32+16,x1);
  }
}
inline void solve64(float* delta,const float* a,const float* inter,
                    const BF* v,const float* beta,int m,int64_t vs,int64_t H,int h) {
  for(int i=0;i<m;++i) {
    const auto b=_mm512_set1_ps(beta[int64_t(i)*H+h]);
    __m512 x0=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs),
                                               _mm512_loadu_ps(inter+i*64)));
    __m512 x1=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs+16),
                                               _mm512_loadu_ps(inter+i*64+16)));
    __m512 x2=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs+32),
                                               _mm512_loadu_ps(inter+i*64+32)));
    __m512 x3=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs+48),
                                               _mm512_loadu_ps(inter+i*64+48)));
    for(int j=0;j<i;++j) {
      const auto c=_mm512_set1_ps(a[i*C+j]);
      x0=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*64),x0);
      x1=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*64+16),x1);
      x2=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*64+32),x2);
      x3=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*64+48),x3);
    }
    _mm512_storeu_ps(delta+i*64,x0);
    _mm512_storeu_ps(delta+i*64+16,x1);
    _mm512_storeu_ps(delta+i*64+32,x2);
    _mm512_storeu_ps(delta+i*64+48,x3);
  }
}


struct ConsumeStats {
  double phase[2][9]{};
  int64_t count[2]{};
};
// Conditioning is outside the per-phase timers, and changes no tensor values.
// clflush is an artificial memory-cold intervention, not production behavior.
inline void condition_state(float* state,int RV,int mode) {
  if(mode==1) {
    for(int64_t x=0;x<int64_t(RV)*D;x+=16)_mm_clflush(state+x);
    _mm_mfence();
  } else if(mode==2) {
    __m512 sum=_mm512_setzero_ps();
    for(int64_t x=0;x<int64_t(RV)*D;x+=16)
      sum=_mm512_add_ps(sum,_mm512_loadu_ps(state+x));
    volatile float sink=_mm512_reduce_add_ps(sum);(void)sink;
    asm volatile("" : : "r"(state) : "memory");
  }
}

inline void consume(const Prepared& p,kda_cache_vecnorm_prefill::RowWork& z,
                    BF* op,float* state,const BF* vp,const float* bet,
                    int64_t start,int m,int h,int v0,int RV,int64_t H,
                    int64_t vs,int64_t vh,ConsumeStats* observe,int bucket,int cache_mode) {
  condition_state(state,RV,cache_mode);
  double last=observe?kda_cache_vecnorm_prefill::flow_stamp():0;
  auto mark=[&](int p) { if(observe) { const double now=kda_cache_vecnorm_prefill::flow_stamp(); observe->phase[bucket][p]+=now-last;last=now; } };
  if(observe)++observe->count[bucket];
  kda_cache_vecnorm_prefill::pack_state_rows(z.state_b.data(),state,RV);
  mark(0);
  at::native::cpublas::brgemm(2*m,RV,D,D,RV,RV,false,
      p.rb,z.state_b.data(),z.inter.data());
  mark(1);
  const BF* values=vp+start*vs+h*vh+v0;
  const float* beta=bet+start*H;
  if(RV==128)
    kc_solve_128(z.delta.data(),p.a,z.inter.data(),values,beta,m,C,vs,H,h);
  else if(RV==64)solve64(z.delta.data(),p.a,z.inter.data(),values,beta,m,vs,H,h);
  else solve32(z.delta.data(),p.a,z.inter.data(),values,beta,m,vs,H,h);
  std::fill(z.delta.begin()+int64_t(m)*RV,z.delta.end(),0.f);
  mark(2);
  pack_b(z.delta_b.data(),z.delta.data(),C,RV,RV);
  mark(3);
  at::native::cpublas::brgemm(m,RV,C,C,RV,RV,true,
      p.coeff,z.delta_b.data(),z.inter.data()+int64_t(m)*RV);
  mark(4);
  for(int i=0;i<m;++i)for(int d=0;d<RV;d+=16)
    _mm256_storeu_si256((__m256i*)(op+((start+i)*H+h)*D+v0+d),
      (__m256i)_mm512_cvtneps_pbh(
        _mm512_loadu_ps(z.inter.data()+int64_t(m+i)*RV+d)));
  mark(5);
  blocked_delta(z.delta_t.data(),z.delta.data(),m,RV,C,RV);
  mark(6);
  for(int r=0;r<RV;++r)for(int d=0;d<D;d+=16)
    _mm512_storeu_ps(state+int64_t(r)*D+d,
      _mm512_mul_ps(_mm512_loadu_ps(state+int64_t(r)*D+d),
                    _mm512_load_ps(p.tail+d)));
  mark(7);
  at::native::cpublas::brgemm(RV,D,C,C,D,D,true,z.delta_t.data(),p.wb,state);
  mark(8);
}

// scope: 0=domain-paired team, 1=global. prep_mode: 0=shared, 1=private W1, 2=private window.
// Instrumentation is a separate entrypoint, never used in latency comparisons.
FullResult execute(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
                   const at::Tensor& g,const at::Tensor& beta,const at::Tensor& states,
                   const at::Tensor& indices,const at::Tensor& cu,
                   int64_t chunk,int64_t pv,int64_t window,int64_t scope,
                   int64_t prep_mode,int64_t output_mode,bool reuse_workspace,
                   bool profile,int64_t cache_mode) {
  TORCH_CHECK(q.device().is_cpu()&&k.device().is_cpu()&&v.device().is_cpu()&&
              g.device().is_cpu()&&beta.device().is_cpu()&&states.device().is_cpu()&&
              indices.device().is_cpu()&&cu.device().is_cpu(),"CPU tensors required");
  TORCH_CHECK(q.scalar_type()==at::kBFloat16&&q.dim()==3&&q.size(2)==D&&q.stride(2)==1&&
              k.sizes()==q.sizes()&&v.sizes()==q.sizes()&&
              k.scalar_type()==at::kBFloat16&&v.scalar_type()==at::kBFloat16&&
              k.stride(2)==1&&v.stride(2)==1,"q/k/v BF16 [T,H,128]");
  const int64_t T=q.size(0),H=q.size(1),N=indices.numel();
  TORCH_CHECK(g.sizes()==q.sizes()&&g.scalar_type()==at::kFloat&&g.is_contiguous()&&
              beta.scalar_type()==at::kFloat&&beta.dim()==2&&beta.size(0)==T&&beta.size(1)==H&&
              beta.is_contiguous(),"g/beta FP32 contiguous");
  TORCH_CHECK(states.scalar_type()==at::kFloat&&states.dim()==4&&
              states.size(1)==H&&states.size(2)==D&&states.size(3)==D&&
              states.is_contiguous(),"state FP32 [slot,H,128,128]");
  TORCH_CHECK(indices.scalar_type()==at::kInt&&indices.is_contiguous()&&
              cu.scalar_type()==at::kInt&&cu.is_contiguous()&&cu.numel()==N+1,
              "indices/cu int32");
  TORCH_CHECK(chunk==C&&(pv==1||pv==2||pv==4)&&window>=1&&window<=16&&
              (scope==0||scope==1)&&(prep_mode>=0&&prep_mode<=2)&&
              (scope==0||prep_mode==0)&&(prep_mode!=1||window==1)&&
              output_mode>=0&&output_mode<=2&&cache_mode>=0&&cache_mode<=2,"C32, pv1/2/4, valid window/scope/prep/output");
  const auto* ip=indices.data_ptr<int32_t>();
  const auto* cp=cu.data_ptr<int32_t>();
  TORCH_CHECK(cp[0]==0&&cp[N]==T,"cu covers tokens");
  CallScratch local_call;
  CallScratch& call=reuse_workspace?reusable_call:local_call;
  call.resize(call.chunks,N);
  auto& chunks=call.chunks;
  int64_t max_chunks=0;
  for(int64_t n=0;n<N;++n) {
    TORCH_CHECK(ip[n]>=-1&&ip[n]<states.size(0)&&cp[n]>=0&&cp[n]<=cp[n+1],
                "valid slots/cu");
    for(int64_t j=0;j<n;++j)
      TORCH_CHECK(ip[n]<0||ip[n]!=ip[j],"duplicate live slot");
    chunks[n]=ip[n]<0?0:(int64_t(cp[n+1])-cp[n]+C-1)/C;
    max_chunks=std::max(max_chunks,chunks[n]);
  }
  kda_cache_vecnorm_reference::OutputScope output_scope{int(output_mode)};
  auto output=kda_cache_vecnorm_reference::flow_empty_output(q,indices,cu);
  int P=at::get_num_threads();
  TORCH_CHECK(P>=pv,"worker count below pv");
  at::Tensor metrics=profile?at::zeros({P,29},q.options().dtype(at::kDouble)):at::Tensor();
  if(max_chunks==0||H==0)return {output,states,metrics};

  const BF* qp=q.data_ptr<BF>();const BF* kp=k.data_ptr<BF>();
  const BF* vp=v.data_ptr<BF>();const float* gp=g.data_ptr<float>();
  const float* bet=beta.data_ptr<float>();float* sp=states.data_ptr<float>();
  BF* op=output.data_ptr<BF>();
  const int64_t qs=q.stride(0),qh=q.stride(1),ks=k.stride(0),kh=k.stride(1);
  const int64_t vs=v.stride(0),vh=v.stride(1);
  const int RV=D/int(pv),W=int(window);
  const int64_t heads=N*H;
  const int64_t max_slots=scope==0?(P/int(pv))*2*W:heads*2*W;
  auto& ws=call.prepared;
  if(prep_mode==0)ws.ensure(max_slots);
  call.workers(P,int(pv),int(scope));
  auto& cpus=call.cpus;auto& domain=call.domain;
  auto& team_of=call.team_of;auto& rank_of=call.rank_of;auto& order=call.order;
  auto& barriers=call.barriers;
  int actual_workers=0,team_count=0;

#pragma omp parallel num_threads(P)
  {
    const int tid=omp_get_thread_num();
    const int actual=omp_get_num_threads();
    const int cpu=sched_getcpu();
    cpus[tid]=cpu;domain[tid]=cpu>=0&&cpu<120?cpu/40:cpu;
#pragma omp barrier
#pragma omp single
    {
      actual_workers=actual;
      if(scope==0) {
        std::iota(order.begin(),order.begin()+actual,0);
        std::sort(order.begin(),order.begin()+actual,[&](int a,int b){
          if(domain[a]!=domain[b])return domain[a]<domain[b];
          return cpus[a]<cpus[b];
        });
        team_count=actual/int(pv);
        for(int i=0;i<team_count*pv;++i) {
          team_of[order[i]]=i/int(pv);
          rank_of[order[i]]=i%int(pv);
        }
      }
    }
    ScopedFTZ denormal_scope;
    std::unique_ptr<WorkerScratch> local_worker;
    if(!reuse_workspace)local_worker=std::make_unique<WorkerScratch>();
    WorkerScratch& scratch=reuse_workspace?reusable_worker:*local_worker;
    auto& prep=scratch.prep;
    auto& rows=scratch.row_work(RV);
    if(prep_mode!=0)scratch.private_prepared.ensure(prep_mode==1?1:W);
    Prepared* private_prep=scratch.private_prepared.data();
    Prepared* private_window=scratch.private_prepared.data();
    double prep_ns=0,consume_ns=0,wait_ns=0;
    ConsumeStats consume_stats;
    const double loop_start=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
    if(scope==0&&team_of[tid]>=0) {
      const int team=team_of[tid],rank=rank_of[tid];
      for(int64_t task=team;task<heads;task+=team_count) {
        const int64_t n=task/H;const int h=int(task%H);
        if(chunks[n]==0)continue;
        const int64_t total=chunks[n];
        float* state=sp+(int64_t(ip[n])*H+h)*D*D+int64_t(rank*RV)*D;
        if(prep_mode==1) {
          for(int64_t c=0;c<total;++c) {
            const int64_t start=int64_t(cp[n])+c*C;
            const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
            const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
            prepare(*private_prep,prep,qp,kp,gp,bet,start,m,h,H,qs,qh,ks,kh);
            if(profile)prep_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            const double t1=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
            consume(*private_prep,rows,op,state,vp,bet,start,m,h,rank*RV,RV,H,vs,vh,profile?&consume_stats:nullptr,0,int(cache_mode));
            if(profile)consume_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t1;
          }
        } else if(prep_mode==2) {
          // Private window: duplicate preparation, then consume in time order.
          for(int64_t first=0;first<total;first+=W) {
            const int wc=int(std::min<int64_t>(W,total-first));
            for(int c=0;c<wc;++c) {
              const int64_t start=int64_t(cp[n])+(first+c)*C;
              const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
              const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
              prepare(private_window[c],prep,qp,kp,gp,bet,start,m,h,H,qs,qh,ks,kh);
              if(profile)prep_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            }
            for(int c=0;c<wc;++c) {
              const int64_t start=int64_t(cp[n])+(first+c)*C;
              const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
              const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
              consume(private_window[c],rows,op,state,vp,bet,start,m,h,rank*RV,RV,H,vs,vh,profile?&consume_stats:nullptr,c==0?0:1,int(cache_mode));
              if(profile)consume_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            }
          }
        } else {
          for(int64_t first=0;first<total;first+=W) {
            const int wc=int(std::min<int64_t>(W,total-first));
            const int slot=int((first/W)&1);
            for(int c=rank;c<wc;c+=pv) {
              const int64_t start=int64_t(cp[n])+(first+c)*C;
              const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
              const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
              prepare(ws.data()[(team*2+slot)*W+c],prep,qp,kp,gp,bet,
                      start,m,h,H,qs,qh,ks,kh);
              if(profile)prep_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            }
            barriers[team].wait(int(pv),profile?&wait_ns:nullptr);
            for(int c=0;c<wc;++c) {
              const int64_t start=int64_t(cp[n])+(first+c)*C;
              const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
              const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
              consume(ws.data()[(team*2+slot)*W+c],rows,op,state,
                      vp,bet,start,m,h,rank*RV,RV,H,vs,vh,profile?&consume_stats:nullptr,c==0?0:1,int(cache_mode));
              if(profile)consume_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            }
          }
          // Both ranks finish this head before its buffers serve another head.
          barriers[team].wait(int(pv),profile?&wait_ns:nullptr);
        }
      }
    } else if(scope==1) {
      for(int64_t first=0;first<max_chunks;first+=W) {
        const int slot=int((first/W)&1);
        for(int64_t job=tid;job<heads*W;job+=actual) {
          const int64_t task=job/W;const int c=int(job%W);
          const int64_t n=task/H;const int h=int(task%H);
          if(first+c>=chunks[n])continue;
          const int64_t start=int64_t(cp[n])+(first+c)*C;
          const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
          const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
          prepare(ws.data()[(task*2+slot)*W+c],prep,qp,kp,gp,bet,
                  start,m,h,H,qs,qh,ks,kh);
          if(profile)prep_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
        }
        const double wb=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
#pragma omp barrier
        if(profile)wait_ns+=kda_cache_vecnorm_prefill::flow_stamp()-wb;
        for(int64_t job=tid;job<heads*pv;job+=actual) {
          const int64_t task=job/pv;const int rank=int(job%pv);
          const int64_t n=task/H;const int h=int(task%H);
          if(first>=chunks[n])continue;
          float* state=sp+(int64_t(ip[n])*H+h)*D*D+int64_t(rank*RV)*D;
          const int wc=int(std::min<int64_t>(W,chunks[n]-first));
          for(int c=0;c<wc;++c) {
            const int64_t start=int64_t(cp[n])+(first+c)*C;
            const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
            const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
            consume(ws.data()[(task*2+slot)*W+c],rows,op,state,
                    vp,bet,start,m,h,rank*RV,RV,H,vs,vh,profile?&consume_stats:nullptr,c==0?0:1,int(cache_mode));
            if(profile)consume_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
          }
        }
      }
    }
    at::native::cpublas::brgemm_release();
    if(profile) {
      double* row=metrics.data_ptr<double>()+tid*29;
      cpu_set_t affinity;CPU_ZERO(&affinity);sched_getaffinity(0,sizeof(affinity),&affinity);
      row[0]=cpu;row[1]=domain[tid];row[2]=team_of[tid];row[3]=rank_of[tid];
      row[4]=prep_ns*1e-6;row[5]=consume_ns*1e-6;row[6]=wait_ns*1e-6;
      row[7]=(kda_cache_vecnorm_prefill::flow_stamp()-loop_start)*1e-6;
      row[8]=CPU_COUNT(&affinity);
      for(int b=0;b<2;++b) { row[9+b*10]=consume_stats.count[b];
        for(int p=0;p<9;++p)row[10+b*10+p]=consume_stats.phase[b][p]*1e-6; }
    }
  }
  TORCH_CHECK(actual_workers==P,"OpenMP worker count differs from PyTorch thread budget");
  return {output,states,metrics};
}
Result prefill(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
               const at::Tensor& g,const at::Tensor& beta,const at::Tensor& states,
               const at::Tensor& indices,const at::Tensor& cu,
               int64_t chunk,int64_t pv,int64_t window,int64_t scope,
               int64_t prep_mode,int64_t output_mode,bool reuse_workspace,int64_t cache_mode) {
  auto r=execute(q,k,v,g,beta,states,indices,cu,
                 chunk,pv,window,scope,prep_mode,output_mode,reuse_workspace,false,cache_mode);
  return {std::get<0>(r),std::get<1>(r)};
}
FullResult profile_prefill(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
                           const at::Tensor& g,const at::Tensor& beta,const at::Tensor& states,
                           const at::Tensor& indices,const at::Tensor& cu,
                           int64_t chunk,int64_t pv,int64_t window,int64_t scope,
                           int64_t prep_mode,int64_t output_mode,bool reuse_workspace,int64_t cache_mode) {
  return execute(q,k,v,g,beta,states,indices,cu,
                 chunk,pv,window,scope,prep_mode,output_mode,reuse_workspace,true,cache_mode);
}
} // namespace kda_cw32
TORCH_LIBRARY(kda_cw32,m) {
  m.def("prefill(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor indices, Tensor cu, int chunk, int pv, int window, int scope, int prep_mode, int output_mode, bool reuse_workspace, int cache_mode) -> (Tensor, Tensor(a!))");
  m.def("profile_prefill(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor indices, Tensor cu, int chunk, int pv, int window, int scope, int prep_mode, int output_mode, bool reuse_workspace, int cache_mode) -> (Tensor, Tensor(a!), Tensor)");
}
TORCH_LIBRARY_IMPL(kda_cw32,CPU,m) {
  m.impl("prefill",kda_cw32::prefill);
  m.impl("profile_prefill",kda_cw32::profile_prefill);
}

namespace kda_cw32 {
int64_t growth() { return scratch_growths.load(std::memory_order_relaxed); }
int64_t prepared_bytes() { return sizeof(Prepared); }
}
TORCH_LIBRARY_FRAGMENT(kda_cw32,m) {
 m.def("growth() -> int");m.impl("growth",kda_cw32::growth);
 m.def("prepared_bytes() -> int");m.impl("prepared_bytes",kda_cw32::prepared_bytes);
}

// Experimental C32 intra-head cooperative prefill. Appended to the frozen
// vector-normalized kda_cache source; production routing stays unchanged.
#include <atomic>
#include <numeric>

namespace kda_cw64 {
constexpr int C=64;
using Result=std::tuple<at::Tensor,at::Tensor>;
using FullResult=std::tuple<at::Tensor,at::Tensor,at::Tensor>;

struct alignas(64) Prepared {
  BF rb[2*C*D];
  BF coeff[C*C];
  float a[C*C];
  BF wb[C*D];
  alignas(64) float tail[D];
};
static_assert(sizeof(Prepared)%64==0);

#ifdef AMX_KDA_SCRATCH_AUDIT
std::atomic<int64_t> scratch_growths{0};
#endif
inline void scratch_grew(int64_t count=1) {
#ifdef AMX_KDA_SCRATCH_AUDIT
  scratch_growths.fetch_add(count,std::memory_order_relaxed);
#endif
}
struct Workspace {
  std::unique_ptr<Prepared[]> buffers;
  size_t capacity=0;
  void ensure(size_t count) {
    if(count>capacity) { buffers.reset(new Prepared[count]); capacity=count; scratch_grew(); }
  }
  Prepared* data() { return buffers.get(); }
};
// C is fixed. Keep one RowWork for each supported RV so alternating pv
// does not resize scratch or reinterpret stale leading dimensions.
struct WorkerScratch {
  kda_cache_vecnorm_prefill::PrepWork prep{C};
  std::array<std::unique_ptr<kda_cache_vecnorm_prefill::RowWork>,3> rows;
  Workspace private_prepared;
  WorkerScratch() { scratch_grew(4); }
  kda_cache_vecnorm_prefill::RowWork& row_work(int RV) {
    const int slot=RV==128?0:(RV==64?1:2);
    if(!rows[slot]) {
      rows[slot]=std::make_unique<kda_cache_vecnorm_prefill::RowWork>(C,RV);
      scratch_grew(6); // RowWork object plus its five vector buffers.
    }
    return *rows[slot];
  }
};
thread_local WorkerScratch reusable_worker;

struct alignas(64) TeamBarrier {
  std::atomic<int> arrived{0}, generation{0};
  void wait(int participants,double* waited_ns) {
    const double start=waited_ns?kda_cache_vecnorm_prefill::flow_stamp():0;
    const int seen=generation.load(std::memory_order_acquire);
    if(arrived.fetch_add(1,std::memory_order_acq_rel)==participants-1) {
      arrived.store(0,std::memory_order_relaxed);
      generation.store(seen+1,std::memory_order_release);
    } else {
      while(generation.load(std::memory_order_acquire)==seen) _mm_pause();
    }
    if(waited_ns)*waited_ns+=kda_cache_vecnorm_prefill::flow_stamp()-start;
  }
};

struct CallScratch {
  Workspace prepared;
  std::vector<int64_t> chunks;
  std::vector<int> cpus,domain,team_of,rank_of,order;
  std::unique_ptr<TeamBarrier[]> barriers;
  int barrier_capacity=0;
  template<class T> void resize(std::vector<T>& v,size_t count) {
    if(v.capacity()<count) { v.reserve(count); scratch_grew(); }
    v.resize(count);
  }
  void workers(int P,int pv,int scope) {
    resize(cpus,P);resize(domain,P);resize(team_of,P);resize(rank_of,P);resize(order,P);
    std::fill(cpus.begin(),cpus.end(),-1);
    std::fill(domain.begin(),domain.end(),-1);
    std::fill(team_of.begin(),team_of.end(),-1);
    std::fill(rank_of.begin(),rank_of.end(),-1);
    if(scope==0) {
      const int teams=P/pv;
      if(teams>barrier_capacity) {
        barriers.reset(new TeamBarrier[teams]);barrier_capacity=teams;scratch_grew();
      }
      // Previous call has left its synchronous OpenMP region before reset.
      for(int t=0;t<teams;++t) {
        barriers[t].arrived.store(0,std::memory_order_relaxed);
        barriers[t].generation.store(0,std::memory_order_relaxed);
      }
    }
  }
};
thread_local CallScratch reusable_call;

inline void prepare(Prepared& dst,kda_cache_vecnorm_prefill::PrepWork& z,
                    const BF* qp,const BF* kp,const float* gp,const float* bet,
                    int64_t start,int m,int h,int64_t H,int64_t qs,int64_t qh,
                    int64_t ks,int64_t kh) {
  for(int i=0;i<m;++i)
    norm_row_vecnorm(z.q.data()+int64_t(i)*D,z.k.data()+int64_t(i)*D,
                     z.alpha.data()+int64_t(i)*D,
                     qp+(start+i)*qs+h*qh,kp+(start+i)*ks+h*kh,
                     gp+((start+i)*H+h)*D);
  alignas(64) float cumulative[D];
  std::fill(cumulative,cumulative+D,1.f);
  kc_incoming_bf16(dst.rb,z.q.data(),z.k.data(),z.alpha.data(),m,cumulative);
  std::fill(z.coeff.begin(),z.coeff.end(),0.f);
  kc_coeff_regs(z.coeff.data(),dst.a,z.q.data(),z.k.data(),z.alpha.data(),
                bet+start*H,m,C,H,h);
  for(int p=0;p<C*C;p+=16)
    _mm256_storeu_si256((__m256i*)(dst.coeff+p),
      (__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(z.coeff.data()+p)));
  std::fill(dst.tail,dst.tail+D,1.f);
  paired_weight(dst.wb,z.k.data(),z.alpha.data(),m,D,dst.tail);
  const int padded_pairs=((m+1)/2)*2;
  std::fill(dst.wb+int64_t(padded_pairs)*D,dst.wb+int64_t(C)*D,BF(0));
}

inline void solve32(float* delta,const float* a,const float* inter,
                    const BF* v,const float* beta,int m,int64_t vs,int64_t H,int h) {
  for(int i=0;i<m;++i) {
    const auto b=_mm512_set1_ps(beta[int64_t(i)*H+h]);
    __m512 x0=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs),
                                               _mm512_loadu_ps(inter+i*32)));
    __m512 x1=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs+16),
                                               _mm512_loadu_ps(inter+i*32+16)));
    for(int j=0;j<i;++j) {
      const auto c=_mm512_set1_ps(a[i*C+j]);
      x0=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*32),x0);
      x1=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*32+16),x1);
    }
    _mm512_storeu_ps(delta+i*32,x0);
    _mm512_storeu_ps(delta+i*32+16,x1);
  }
}
inline void solve64(float* delta,const float* a,const float* inter,
                    const BF* v,const float* beta,int m,int64_t vs,int64_t H,int h) {
  for(int i=0;i<m;++i) {
    const auto b=_mm512_set1_ps(beta[int64_t(i)*H+h]);
    __m512 x0=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs),
                                               _mm512_loadu_ps(inter+i*64)));
    __m512 x1=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs+16),
                                               _mm512_loadu_ps(inter+i*64+16)));
    __m512 x2=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs+32),
                                               _mm512_loadu_ps(inter+i*64+32)));
    __m512 x3=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs+48),
                                               _mm512_loadu_ps(inter+i*64+48)));
    for(int j=0;j<i;++j) {
      const auto c=_mm512_set1_ps(a[i*C+j]);
      x0=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*64),x0);
      x1=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*64+16),x1);
      x2=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*64+32),x2);
      x3=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*64+48),x3);
    }
    _mm512_storeu_ps(delta+i*64,x0);
    _mm512_storeu_ps(delta+i*64+16,x1);
    _mm512_storeu_ps(delta+i*64+32,x2);
    _mm512_storeu_ps(delta+i*64+48,x3);
  }
}


struct ConsumeStats {
  double phase[2][9]{};
  int64_t count[2]{};
};
// Conditioning is outside the per-phase timers, and changes no tensor values.
// clflush is an artificial memory-cold intervention, not production behavior.
inline void condition_state(float* state,int RV,int mode) {
  if(mode==1) {
    for(int64_t x=0;x<int64_t(RV)*D;x+=16)_mm_clflush(state+x);
    _mm_mfence();
  } else if(mode==2) {
    __m512 sum=_mm512_setzero_ps();
    for(int64_t x=0;x<int64_t(RV)*D;x+=16)
      sum=_mm512_add_ps(sum,_mm512_loadu_ps(state+x));
    volatile float sink=_mm512_reduce_add_ps(sum);(void)sink;
    asm volatile("" : : "r"(state) : "memory");
  }
}

inline void consume(const Prepared& p,kda_cache_vecnorm_prefill::RowWork& z,
                    BF* op,float* state,const BF* vp,const float* bet,
                    int64_t start,int m,int h,int v0,int RV,int64_t H,
                    int64_t vs,int64_t vh,ConsumeStats* observe,int bucket,int cache_mode) {
  condition_state(state,RV,cache_mode);
  double last=observe?kda_cache_vecnorm_prefill::flow_stamp():0;
  auto mark=[&](int p) { if(observe) { const double now=kda_cache_vecnorm_prefill::flow_stamp(); observe->phase[bucket][p]+=now-last;last=now; } };
  if(observe)++observe->count[bucket];
  kda_cache_vecnorm_prefill::pack_state_rows(z.state_b.data(),state,RV);
  mark(0);
  at::native::cpublas::brgemm(2*m,RV,D,D,RV,RV,false,
      p.rb,z.state_b.data(),z.inter.data());
  mark(1);
  const BF* values=vp+start*vs+h*vh+v0;
  const float* beta=bet+start*H;
  if(RV==128)
    kc_solve_128(z.delta.data(),p.a,z.inter.data(),values,beta,m,C,vs,H,h);
  else if(RV==64)solve64(z.delta.data(),p.a,z.inter.data(),values,beta,m,vs,H,h);
  else solve32(z.delta.data(),p.a,z.inter.data(),values,beta,m,vs,H,h);
  std::fill(z.delta.begin()+int64_t(m)*RV,z.delta.end(),0.f);
  mark(2);
  pack_b(z.delta_b.data(),z.delta.data(),C,RV,RV);
  mark(3);
  at::native::cpublas::brgemm(m,RV,C,C,RV,RV,true,
      p.coeff,z.delta_b.data(),z.inter.data()+int64_t(m)*RV);
  mark(4);
  for(int i=0;i<m;++i)for(int d=0;d<RV;d+=16)
    _mm256_storeu_si256((__m256i*)(op+((start+i)*H+h)*D+v0+d),
      (__m256i)_mm512_cvtneps_pbh(
        _mm512_loadu_ps(z.inter.data()+int64_t(m+i)*RV+d)));
  mark(5);
  blocked_delta(z.delta_t.data(),z.delta.data(),m,RV,C,RV);
  mark(6);
  for(int r=0;r<RV;++r)for(int d=0;d<D;d+=16)
    _mm512_storeu_ps(state+int64_t(r)*D+d,
      _mm512_mul_ps(_mm512_loadu_ps(state+int64_t(r)*D+d),
                    _mm512_load_ps(p.tail+d)));
  mark(7);
  at::native::cpublas::brgemm(RV,D,C,C,D,D,true,z.delta_t.data(),p.wb,state);
  mark(8);
}

// scope: 0=domain-paired team, 1=global. prep_mode: 0=shared, 1=private W1, 2=private window.
// Instrumentation is a separate entrypoint, never used in latency comparisons.
FullResult execute(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
                   const at::Tensor& g,const at::Tensor& beta,const at::Tensor& states,
                   const at::Tensor& indices,const at::Tensor& cu,
                   int64_t chunk,int64_t pv,int64_t window,int64_t scope,
                   int64_t prep_mode,int64_t output_mode,bool reuse_workspace,
                   bool profile,int64_t cache_mode) {
  TORCH_CHECK(q.device().is_cpu()&&k.device().is_cpu()&&v.device().is_cpu()&&
              g.device().is_cpu()&&beta.device().is_cpu()&&states.device().is_cpu()&&
              indices.device().is_cpu()&&cu.device().is_cpu(),"CPU tensors required");
  TORCH_CHECK(q.scalar_type()==at::kBFloat16&&q.dim()==3&&q.size(2)==D&&q.stride(2)==1&&
              k.sizes()==q.sizes()&&v.sizes()==q.sizes()&&
              k.scalar_type()==at::kBFloat16&&v.scalar_type()==at::kBFloat16&&
              k.stride(2)==1&&v.stride(2)==1,"q/k/v BF16 [T,H,128]");
  const int64_t T=q.size(0),H=q.size(1),N=indices.numel();
  TORCH_CHECK(g.sizes()==q.sizes()&&g.scalar_type()==at::kFloat&&g.is_contiguous()&&
              beta.scalar_type()==at::kFloat&&beta.dim()==2&&beta.size(0)==T&&beta.size(1)==H&&
              beta.is_contiguous(),"g/beta FP32 contiguous");
  TORCH_CHECK(states.scalar_type()==at::kFloat&&states.dim()==4&&
              states.size(1)==H&&states.size(2)==D&&states.size(3)==D&&
              states.is_contiguous(),"state FP32 [slot,H,128,128]");
  TORCH_CHECK(indices.scalar_type()==at::kInt&&indices.is_contiguous()&&
              cu.scalar_type()==at::kInt&&cu.is_contiguous()&&cu.numel()==N+1,
              "indices/cu int32");
  TORCH_CHECK(chunk==C&&(pv==1||pv==2||pv==4)&&window>=1&&window<=16&&
              (scope==0||scope==1)&&(prep_mode>=0&&prep_mode<=2)&&
              (scope==0||prep_mode==0)&&(prep_mode!=1||window==1)&&
              output_mode>=0&&output_mode<=2&&cache_mode>=0&&cache_mode<=2,"C32, pv1/2/4, valid window/scope/prep/output");
  const auto* ip=indices.data_ptr<int32_t>();
  const auto* cp=cu.data_ptr<int32_t>();
  TORCH_CHECK(cp[0]==0&&cp[N]==T,"cu covers tokens");
  CallScratch local_call;
  CallScratch& call=reuse_workspace?reusable_call:local_call;
  call.resize(call.chunks,N);
  auto& chunks=call.chunks;
  int64_t max_chunks=0;
  for(int64_t n=0;n<N;++n) {
    TORCH_CHECK(ip[n]>=-1&&ip[n]<states.size(0)&&cp[n]>=0&&cp[n]<=cp[n+1],
                "valid slots/cu");
    for(int64_t j=0;j<n;++j)
      TORCH_CHECK(ip[n]<0||ip[n]!=ip[j],"duplicate live slot");
    chunks[n]=ip[n]<0?0:(int64_t(cp[n+1])-cp[n]+C-1)/C;
    max_chunks=std::max(max_chunks,chunks[n]);
  }
  kda_cache_vecnorm_reference::OutputScope output_scope{int(output_mode)};
  auto output=kda_cache_vecnorm_reference::flow_empty_output(q,indices,cu);
  int P=at::get_num_threads();
  TORCH_CHECK(P>=pv,"worker count below pv");
  at::Tensor metrics=profile?at::zeros({P,29},q.options().dtype(at::kDouble)):at::Tensor();
  if(max_chunks==0||H==0)return {output,states,metrics};

  const BF* qp=q.data_ptr<BF>();const BF* kp=k.data_ptr<BF>();
  const BF* vp=v.data_ptr<BF>();const float* gp=g.data_ptr<float>();
  const float* bet=beta.data_ptr<float>();float* sp=states.data_ptr<float>();
  BF* op=output.data_ptr<BF>();
  const int64_t qs=q.stride(0),qh=q.stride(1),ks=k.stride(0),kh=k.stride(1);
  const int64_t vs=v.stride(0),vh=v.stride(1);
  const int RV=D/int(pv),W=int(window);
  const int64_t heads=N*H;
  const int64_t max_slots=scope==0?(P/int(pv))*2*W:heads*2*W;
  auto& ws=call.prepared;
  if(prep_mode==0)ws.ensure(max_slots);
  call.workers(P,int(pv),int(scope));
  auto& cpus=call.cpus;auto& domain=call.domain;
  auto& team_of=call.team_of;auto& rank_of=call.rank_of;auto& order=call.order;
  auto& barriers=call.barriers;
  int actual_workers=0,team_count=0;

#pragma omp parallel num_threads(P)
  {
    const int tid=omp_get_thread_num();
    const int actual=omp_get_num_threads();
    const int cpu=sched_getcpu();
    cpus[tid]=cpu;domain[tid]=cpu>=0&&cpu<120?cpu/40:cpu;
#pragma omp barrier
#pragma omp single
    {
      actual_workers=actual;
      if(scope==0) {
        std::iota(order.begin(),order.begin()+actual,0);
        std::sort(order.begin(),order.begin()+actual,[&](int a,int b){
          if(domain[a]!=domain[b])return domain[a]<domain[b];
          return cpus[a]<cpus[b];
        });
        team_count=actual/int(pv);
        for(int i=0;i<team_count*pv;++i) {
          team_of[order[i]]=i/int(pv);
          rank_of[order[i]]=i%int(pv);
        }
      }
    }
    ScopedFTZ denormal_scope;
    std::unique_ptr<WorkerScratch> local_worker;
    if(!reuse_workspace)local_worker=std::make_unique<WorkerScratch>();
    WorkerScratch& scratch=reuse_workspace?reusable_worker:*local_worker;
    auto& prep=scratch.prep;
    auto& rows=scratch.row_work(RV);
    if(prep_mode!=0)scratch.private_prepared.ensure(prep_mode==1?1:W);
    Prepared* private_prep=scratch.private_prepared.data();
    Prepared* private_window=scratch.private_prepared.data();
    double prep_ns=0,consume_ns=0,wait_ns=0;
    ConsumeStats consume_stats;
    const double loop_start=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
    if(scope==0&&team_of[tid]>=0) {
      const int team=team_of[tid],rank=rank_of[tid];
      for(int64_t task=team;task<heads;task+=team_count) {
        const int64_t n=task/H;const int h=int(task%H);
        if(chunks[n]==0)continue;
        const int64_t total=chunks[n];
        float* state=sp+(int64_t(ip[n])*H+h)*D*D+int64_t(rank*RV)*D;
        if(prep_mode==1) {
          for(int64_t c=0;c<total;++c) {
            const int64_t start=int64_t(cp[n])+c*C;
            const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
            const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
            prepare(*private_prep,prep,qp,kp,gp,bet,start,m,h,H,qs,qh,ks,kh);
            if(profile)prep_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            const double t1=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
            consume(*private_prep,rows,op,state,vp,bet,start,m,h,rank*RV,RV,H,vs,vh,profile?&consume_stats:nullptr,0,int(cache_mode));
            if(profile)consume_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t1;
          }
        } else if(prep_mode==2) {
          // Private window: duplicate preparation, then consume in time order.
          for(int64_t first=0;first<total;first+=W) {
            const int wc=int(std::min<int64_t>(W,total-first));
            for(int c=0;c<wc;++c) {
              const int64_t start=int64_t(cp[n])+(first+c)*C;
              const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
              const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
              prepare(private_window[c],prep,qp,kp,gp,bet,start,m,h,H,qs,qh,ks,kh);
              if(profile)prep_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            }
            for(int c=0;c<wc;++c) {
              const int64_t start=int64_t(cp[n])+(first+c)*C;
              const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
              const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
              consume(private_window[c],rows,op,state,vp,bet,start,m,h,rank*RV,RV,H,vs,vh,profile?&consume_stats:nullptr,c==0?0:1,int(cache_mode));
              if(profile)consume_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            }
          }
        } else {
          for(int64_t first=0;first<total;first+=W) {
            const int wc=int(std::min<int64_t>(W,total-first));
            const int slot=int((first/W)&1);
            for(int c=rank;c<wc;c+=pv) {
              const int64_t start=int64_t(cp[n])+(first+c)*C;
              const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
              const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
              prepare(ws.data()[(team*2+slot)*W+c],prep,qp,kp,gp,bet,
                      start,m,h,H,qs,qh,ks,kh);
              if(profile)prep_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            }
            barriers[team].wait(int(pv),profile?&wait_ns:nullptr);
            for(int c=0;c<wc;++c) {
              const int64_t start=int64_t(cp[n])+(first+c)*C;
              const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
              const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
              consume(ws.data()[(team*2+slot)*W+c],rows,op,state,
                      vp,bet,start,m,h,rank*RV,RV,H,vs,vh,profile?&consume_stats:nullptr,c==0?0:1,int(cache_mode));
              if(profile)consume_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            }
          }
          // Both ranks finish this head before its buffers serve another head.
          barriers[team].wait(int(pv),profile?&wait_ns:nullptr);
        }
      }
    } else if(scope==1) {
      for(int64_t first=0;first<max_chunks;first+=W) {
        const int slot=int((first/W)&1);
        for(int64_t job=tid;job<heads*W;job+=actual) {
          const int64_t task=job/W;const int c=int(job%W);
          const int64_t n=task/H;const int h=int(task%H);
          if(first+c>=chunks[n])continue;
          const int64_t start=int64_t(cp[n])+(first+c)*C;
          const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
          const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
          prepare(ws.data()[(task*2+slot)*W+c],prep,qp,kp,gp,bet,
                  start,m,h,H,qs,qh,ks,kh);
          if(profile)prep_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
        }
        const double wb=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
#pragma omp barrier
        if(profile)wait_ns+=kda_cache_vecnorm_prefill::flow_stamp()-wb;
        for(int64_t job=tid;job<heads*pv;job+=actual) {
          const int64_t task=job/pv;const int rank=int(job%pv);
          const int64_t n=task/H;const int h=int(task%H);
          if(first>=chunks[n])continue;
          float* state=sp+(int64_t(ip[n])*H+h)*D*D+int64_t(rank*RV)*D;
          const int wc=int(std::min<int64_t>(W,chunks[n]-first));
          for(int c=0;c<wc;++c) {
            const int64_t start=int64_t(cp[n])+(first+c)*C;
            const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
            const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
            consume(ws.data()[(task*2+slot)*W+c],rows,op,state,
                    vp,bet,start,m,h,rank*RV,RV,H,vs,vh,profile?&consume_stats:nullptr,c==0?0:1,int(cache_mode));
            if(profile)consume_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
          }
        }
      }
    }
    at::native::cpublas::brgemm_release();
    if(profile) {
      double* row=metrics.data_ptr<double>()+tid*29;
      cpu_set_t affinity;CPU_ZERO(&affinity);sched_getaffinity(0,sizeof(affinity),&affinity);
      row[0]=cpu;row[1]=domain[tid];row[2]=team_of[tid];row[3]=rank_of[tid];
      row[4]=prep_ns*1e-6;row[5]=consume_ns*1e-6;row[6]=wait_ns*1e-6;
      row[7]=(kda_cache_vecnorm_prefill::flow_stamp()-loop_start)*1e-6;
      row[8]=CPU_COUNT(&affinity);
      for(int b=0;b<2;++b) { row[9+b*10]=consume_stats.count[b];
        for(int p=0;p<9;++p)row[10+b*10+p]=consume_stats.phase[b][p]*1e-6; }
    }
  }
  TORCH_CHECK(actual_workers==P,"OpenMP worker count differs from PyTorch thread budget");
  return {output,states,metrics};
}
Result prefill(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
               const at::Tensor& g,const at::Tensor& beta,const at::Tensor& states,
               const at::Tensor& indices,const at::Tensor& cu,
               int64_t chunk,int64_t pv,int64_t window,int64_t scope,
               int64_t prep_mode,int64_t output_mode,bool reuse_workspace,int64_t cache_mode) {
  auto r=execute(q,k,v,g,beta,states,indices,cu,
                 chunk,pv,window,scope,prep_mode,output_mode,reuse_workspace,false,cache_mode);
  return {std::get<0>(r),std::get<1>(r)};
}
FullResult profile_prefill(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
                           const at::Tensor& g,const at::Tensor& beta,const at::Tensor& states,
                           const at::Tensor& indices,const at::Tensor& cu,
                           int64_t chunk,int64_t pv,int64_t window,int64_t scope,
                           int64_t prep_mode,int64_t output_mode,bool reuse_workspace,int64_t cache_mode) {
  return execute(q,k,v,g,beta,states,indices,cu,
                 chunk,pv,window,scope,prep_mode,output_mode,reuse_workspace,true,cache_mode);
}
} // namespace kda_cw64
TORCH_LIBRARY(kda_cw64,m) {
  m.def("prefill(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor indices, Tensor cu, int chunk, int pv, int window, int scope, int prep_mode, int output_mode, bool reuse_workspace, int cache_mode) -> (Tensor, Tensor(a!))");
  m.def("profile_prefill(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor indices, Tensor cu, int chunk, int pv, int window, int scope, int prep_mode, int output_mode, bool reuse_workspace, int cache_mode) -> (Tensor, Tensor(a!), Tensor)");
}
TORCH_LIBRARY_IMPL(kda_cw64,CPU,m) {
  m.impl("prefill",kda_cw64::prefill);
  m.impl("profile_prefill",kda_cw64::profile_prefill);
}

namespace kda_cw64 {
int64_t growth() { return scratch_growths.load(std::memory_order_relaxed); }
int64_t prepared_bytes() { return sizeof(Prepared); }
}
TORCH_LIBRARY_FRAGMENT(kda_cw64,m) {
 m.def("growth() -> int");m.impl("growth",kda_cw64::growth);
 m.def("prepared_bytes() -> int");m.impl("prepared_bytes",kda_cw64::prepared_bytes);
}

// Experimental C32 intra-head cooperative prefill. Appended to the frozen
// vector-normalized kda_cache source; production routing stays unchanged.
#include <atomic>
#include <numeric>

namespace kda_cw128 {
constexpr int C=128;
using Result=std::tuple<at::Tensor,at::Tensor>;
using FullResult=std::tuple<at::Tensor,at::Tensor,at::Tensor>;

struct alignas(64) Prepared {
  BF rb[2*C*D];
  BF coeff[C*C];
  float a[C*C];
  BF wb[C*D];
  alignas(64) float tail[D];
};
static_assert(sizeof(Prepared)%64==0);

#ifdef AMX_KDA_SCRATCH_AUDIT
std::atomic<int64_t> scratch_growths{0};
#endif
inline void scratch_grew(int64_t count=1) {
#ifdef AMX_KDA_SCRATCH_AUDIT
  scratch_growths.fetch_add(count,std::memory_order_relaxed);
#endif
}
struct Workspace {
  std::unique_ptr<Prepared[]> buffers;
  size_t capacity=0;
  void ensure(size_t count) {
    if(count>capacity) { buffers.reset(new Prepared[count]); capacity=count; scratch_grew(); }
  }
  Prepared* data() { return buffers.get(); }
};
// C is fixed. Keep one RowWork for each supported RV so alternating pv
// does not resize scratch or reinterpret stale leading dimensions.
struct WorkerScratch {
  kda_cache_vecnorm_prefill::PrepWork prep{C};
  std::array<std::unique_ptr<kda_cache_vecnorm_prefill::RowWork>,3> rows;
  Workspace private_prepared;
  WorkerScratch() { scratch_grew(4); }
  kda_cache_vecnorm_prefill::RowWork& row_work(int RV) {
    const int slot=RV==128?0:(RV==64?1:2);
    if(!rows[slot]) {
      rows[slot]=std::make_unique<kda_cache_vecnorm_prefill::RowWork>(C,RV);
      scratch_grew(6); // RowWork object plus its five vector buffers.
    }
    return *rows[slot];
  }
};
thread_local WorkerScratch reusable_worker;

struct alignas(64) TeamBarrier {
  std::atomic<int> arrived{0}, generation{0};
  void wait(int participants,double* waited_ns) {
    const double start=waited_ns?kda_cache_vecnorm_prefill::flow_stamp():0;
    const int seen=generation.load(std::memory_order_acquire);
    if(arrived.fetch_add(1,std::memory_order_acq_rel)==participants-1) {
      arrived.store(0,std::memory_order_relaxed);
      generation.store(seen+1,std::memory_order_release);
    } else {
      while(generation.load(std::memory_order_acquire)==seen) _mm_pause();
    }
    if(waited_ns)*waited_ns+=kda_cache_vecnorm_prefill::flow_stamp()-start;
  }
};

struct CallScratch {
  Workspace prepared;
  std::vector<int64_t> chunks;
  std::vector<int> cpus,domain,team_of,rank_of,order;
  std::unique_ptr<TeamBarrier[]> barriers;
  int barrier_capacity=0;
  template<class T> void resize(std::vector<T>& v,size_t count) {
    if(v.capacity()<count) { v.reserve(count); scratch_grew(); }
    v.resize(count);
  }
  void workers(int P,int pv,int scope) {
    resize(cpus,P);resize(domain,P);resize(team_of,P);resize(rank_of,P);resize(order,P);
    std::fill(cpus.begin(),cpus.end(),-1);
    std::fill(domain.begin(),domain.end(),-1);
    std::fill(team_of.begin(),team_of.end(),-1);
    std::fill(rank_of.begin(),rank_of.end(),-1);
    if(scope==0) {
      const int teams=P/pv;
      if(teams>barrier_capacity) {
        barriers.reset(new TeamBarrier[teams]);barrier_capacity=teams;scratch_grew();
      }
      // Previous call has left its synchronous OpenMP region before reset.
      for(int t=0;t<teams;++t) {
        barriers[t].arrived.store(0,std::memory_order_relaxed);
        barriers[t].generation.store(0,std::memory_order_relaxed);
      }
    }
  }
};
thread_local CallScratch reusable_call;

inline void prepare(Prepared& dst,kda_cache_vecnorm_prefill::PrepWork& z,
                    const BF* qp,const BF* kp,const float* gp,const float* bet,
                    int64_t start,int m,int h,int64_t H,int64_t qs,int64_t qh,
                    int64_t ks,int64_t kh) {
  for(int i=0;i<m;++i)
    norm_row_vecnorm(z.q.data()+int64_t(i)*D,z.k.data()+int64_t(i)*D,
                     z.alpha.data()+int64_t(i)*D,
                     qp+(start+i)*qs+h*qh,kp+(start+i)*ks+h*kh,
                     gp+((start+i)*H+h)*D);
  alignas(64) float cumulative[D];
  std::fill(cumulative,cumulative+D,1.f);
  kc_incoming_bf16(dst.rb,z.q.data(),z.k.data(),z.alpha.data(),m,cumulative);
  std::fill(z.coeff.begin(),z.coeff.end(),0.f);
  kc_coeff_regs(z.coeff.data(),dst.a,z.q.data(),z.k.data(),z.alpha.data(),
                bet+start*H,m,C,H,h);
  for(int p=0;p<C*C;p+=16)
    _mm256_storeu_si256((__m256i*)(dst.coeff+p),
      (__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(z.coeff.data()+p)));
  std::fill(dst.tail,dst.tail+D,1.f);
  paired_weight(dst.wb,z.k.data(),z.alpha.data(),m,D,dst.tail);
  const int padded_pairs=((m+1)/2)*2;
  std::fill(dst.wb+int64_t(padded_pairs)*D,dst.wb+int64_t(C)*D,BF(0));
}

inline void solve32(float* delta,const float* a,const float* inter,
                    const BF* v,const float* beta,int m,int64_t vs,int64_t H,int h) {
  for(int i=0;i<m;++i) {
    const auto b=_mm512_set1_ps(beta[int64_t(i)*H+h]);
    __m512 x0=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs),
                                               _mm512_loadu_ps(inter+i*32)));
    __m512 x1=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs+16),
                                               _mm512_loadu_ps(inter+i*32+16)));
    for(int j=0;j<i;++j) {
      const auto c=_mm512_set1_ps(a[i*C+j]);
      x0=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*32),x0);
      x1=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*32+16),x1);
    }
    _mm512_storeu_ps(delta+i*32,x0);
    _mm512_storeu_ps(delta+i*32+16,x1);
  }
}
inline void solve64(float* delta,const float* a,const float* inter,
                    const BF* v,const float* beta,int m,int64_t vs,int64_t H,int h) {
  for(int i=0;i<m;++i) {
    const auto b=_mm512_set1_ps(beta[int64_t(i)*H+h]);
    __m512 x0=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs),
                                               _mm512_loadu_ps(inter+i*64)));
    __m512 x1=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs+16),
                                               _mm512_loadu_ps(inter+i*64+16)));
    __m512 x2=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs+32),
                                               _mm512_loadu_ps(inter+i*64+32)));
    __m512 x3=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs+48),
                                               _mm512_loadu_ps(inter+i*64+48)));
    for(int j=0;j<i;++j) {
      const auto c=_mm512_set1_ps(a[i*C+j]);
      x0=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*64),x0);
      x1=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*64+16),x1);
      x2=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*64+32),x2);
      x3=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*64+48),x3);
    }
    _mm512_storeu_ps(delta+i*64,x0);
    _mm512_storeu_ps(delta+i*64+16,x1);
    _mm512_storeu_ps(delta+i*64+32,x2);
    _mm512_storeu_ps(delta+i*64+48,x3);
  }
}


struct ConsumeStats {
  double phase[2][9]{};
  int64_t count[2]{};
};
// Conditioning is outside the per-phase timers, and changes no tensor values.
// clflush is an artificial memory-cold intervention, not production behavior.
inline void condition_state(float* state,int RV,int mode) {
  if(mode==1) {
    for(int64_t x=0;x<int64_t(RV)*D;x+=16)_mm_clflush(state+x);
    _mm_mfence();
  } else if(mode==2) {
    __m512 sum=_mm512_setzero_ps();
    for(int64_t x=0;x<int64_t(RV)*D;x+=16)
      sum=_mm512_add_ps(sum,_mm512_loadu_ps(state+x));
    volatile float sink=_mm512_reduce_add_ps(sum);(void)sink;
    asm volatile("" : : "r"(state) : "memory");
  }
}

inline void consume(const Prepared& p,kda_cache_vecnorm_prefill::RowWork& z,
                    BF* op,float* state,const BF* vp,const float* bet,
                    int64_t start,int m,int h,int v0,int RV,int64_t H,
                    int64_t vs,int64_t vh,ConsumeStats* observe,int bucket,int cache_mode) {
  condition_state(state,RV,cache_mode);
  double last=observe?kda_cache_vecnorm_prefill::flow_stamp():0;
  auto mark=[&](int p) { if(observe) { const double now=kda_cache_vecnorm_prefill::flow_stamp(); observe->phase[bucket][p]+=now-last;last=now; } };
  if(observe)++observe->count[bucket];
  kda_cache_vecnorm_prefill::pack_state_rows(z.state_b.data(),state,RV);
  mark(0);
  at::native::cpublas::brgemm(2*m,RV,D,D,RV,RV,false,
      p.rb,z.state_b.data(),z.inter.data());
  mark(1);
  const BF* values=vp+start*vs+h*vh+v0;
  const float* beta=bet+start*H;
  if(RV==128)
    kc_solve_128(z.delta.data(),p.a,z.inter.data(),values,beta,m,C,vs,H,h);
  else if(RV==64)solve64(z.delta.data(),p.a,z.inter.data(),values,beta,m,vs,H,h);
  else solve32(z.delta.data(),p.a,z.inter.data(),values,beta,m,vs,H,h);
  std::fill(z.delta.begin()+int64_t(m)*RV,z.delta.end(),0.f);
  mark(2);
  pack_b(z.delta_b.data(),z.delta.data(),C,RV,RV);
  mark(3);
  at::native::cpublas::brgemm(m,RV,C,C,RV,RV,true,
      p.coeff,z.delta_b.data(),z.inter.data()+int64_t(m)*RV);
  mark(4);
  for(int i=0;i<m;++i)for(int d=0;d<RV;d+=16)
    _mm256_storeu_si256((__m256i*)(op+((start+i)*H+h)*D+v0+d),
      (__m256i)_mm512_cvtneps_pbh(
        _mm512_loadu_ps(z.inter.data()+int64_t(m+i)*RV+d)));
  mark(5);
  blocked_delta(z.delta_t.data(),z.delta.data(),m,RV,C,RV);
  mark(6);
  for(int r=0;r<RV;++r)for(int d=0;d<D;d+=16)
    _mm512_storeu_ps(state+int64_t(r)*D+d,
      _mm512_mul_ps(_mm512_loadu_ps(state+int64_t(r)*D+d),
                    _mm512_load_ps(p.tail+d)));
  mark(7);
  at::native::cpublas::brgemm(RV,D,C,C,D,D,true,z.delta_t.data(),p.wb,state);
  mark(8);
}

// scope: 0=domain-paired team, 1=global. prep_mode: 0=shared, 1=private W1, 2=private window.
// Instrumentation is a separate entrypoint, never used in latency comparisons.
FullResult execute(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
                   const at::Tensor& g,const at::Tensor& beta,const at::Tensor& states,
                   const at::Tensor& indices,const at::Tensor& cu,
                   int64_t chunk,int64_t pv,int64_t window,int64_t scope,
                   int64_t prep_mode,int64_t output_mode,bool reuse_workspace,
                   bool profile,int64_t cache_mode) {
  TORCH_CHECK(q.device().is_cpu()&&k.device().is_cpu()&&v.device().is_cpu()&&
              g.device().is_cpu()&&beta.device().is_cpu()&&states.device().is_cpu()&&
              indices.device().is_cpu()&&cu.device().is_cpu(),"CPU tensors required");
  TORCH_CHECK(q.scalar_type()==at::kBFloat16&&q.dim()==3&&q.size(2)==D&&q.stride(2)==1&&
              k.sizes()==q.sizes()&&v.sizes()==q.sizes()&&
              k.scalar_type()==at::kBFloat16&&v.scalar_type()==at::kBFloat16&&
              k.stride(2)==1&&v.stride(2)==1,"q/k/v BF16 [T,H,128]");
  const int64_t T=q.size(0),H=q.size(1),N=indices.numel();
  TORCH_CHECK(g.sizes()==q.sizes()&&g.scalar_type()==at::kFloat&&g.is_contiguous()&&
              beta.scalar_type()==at::kFloat&&beta.dim()==2&&beta.size(0)==T&&beta.size(1)==H&&
              beta.is_contiguous(),"g/beta FP32 contiguous");
  TORCH_CHECK(states.scalar_type()==at::kFloat&&states.dim()==4&&
              states.size(1)==H&&states.size(2)==D&&states.size(3)==D&&
              states.is_contiguous(),"state FP32 [slot,H,128,128]");
  TORCH_CHECK(indices.scalar_type()==at::kInt&&indices.is_contiguous()&&
              cu.scalar_type()==at::kInt&&cu.is_contiguous()&&cu.numel()==N+1,
              "indices/cu int32");
  TORCH_CHECK(chunk==C&&(pv==1||pv==2||pv==4)&&window>=1&&window<=16&&
              (scope==0||scope==1)&&(prep_mode>=0&&prep_mode<=2)&&
              (scope==0||prep_mode==0)&&(prep_mode!=1||window==1)&&
              output_mode>=0&&output_mode<=2&&cache_mode>=0&&cache_mode<=2,"C32, pv1/2/4, valid window/scope/prep/output");
  const auto* ip=indices.data_ptr<int32_t>();
  const auto* cp=cu.data_ptr<int32_t>();
  TORCH_CHECK(cp[0]==0&&cp[N]==T,"cu covers tokens");
  CallScratch local_call;
  CallScratch& call=reuse_workspace?reusable_call:local_call;
  call.resize(call.chunks,N);
  auto& chunks=call.chunks;
  int64_t max_chunks=0;
  for(int64_t n=0;n<N;++n) {
    TORCH_CHECK(ip[n]>=-1&&ip[n]<states.size(0)&&cp[n]>=0&&cp[n]<=cp[n+1],
                "valid slots/cu");
    for(int64_t j=0;j<n;++j)
      TORCH_CHECK(ip[n]<0||ip[n]!=ip[j],"duplicate live slot");
    chunks[n]=ip[n]<0?0:(int64_t(cp[n+1])-cp[n]+C-1)/C;
    max_chunks=std::max(max_chunks,chunks[n]);
  }
  kda_cache_vecnorm_reference::OutputScope output_scope{int(output_mode)};
  auto output=kda_cache_vecnorm_reference::flow_empty_output(q,indices,cu);
  int P=at::get_num_threads();
  TORCH_CHECK(P>=pv,"worker count below pv");
  at::Tensor metrics=profile?at::zeros({P,29},q.options().dtype(at::kDouble)):at::Tensor();
  if(max_chunks==0||H==0)return {output,states,metrics};

  const BF* qp=q.data_ptr<BF>();const BF* kp=k.data_ptr<BF>();
  const BF* vp=v.data_ptr<BF>();const float* gp=g.data_ptr<float>();
  const float* bet=beta.data_ptr<float>();float* sp=states.data_ptr<float>();
  BF* op=output.data_ptr<BF>();
  const int64_t qs=q.stride(0),qh=q.stride(1),ks=k.stride(0),kh=k.stride(1);
  const int64_t vs=v.stride(0),vh=v.stride(1);
  const int RV=D/int(pv),W=int(window);
  const int64_t heads=N*H;
  const int64_t max_slots=scope==0?(P/int(pv))*2*W:heads*2*W;
  auto& ws=call.prepared;
  if(prep_mode==0)ws.ensure(max_slots);
  call.workers(P,int(pv),int(scope));
  auto& cpus=call.cpus;auto& domain=call.domain;
  auto& team_of=call.team_of;auto& rank_of=call.rank_of;auto& order=call.order;
  auto& barriers=call.barriers;
  int actual_workers=0,team_count=0;

#pragma omp parallel num_threads(P)
  {
    const int tid=omp_get_thread_num();
    const int actual=omp_get_num_threads();
    const int cpu=sched_getcpu();
    cpus[tid]=cpu;domain[tid]=cpu>=0&&cpu<120?cpu/40:cpu;
#pragma omp barrier
#pragma omp single
    {
      actual_workers=actual;
      if(scope==0) {
        std::iota(order.begin(),order.begin()+actual,0);
        std::sort(order.begin(),order.begin()+actual,[&](int a,int b){
          if(domain[a]!=domain[b])return domain[a]<domain[b];
          return cpus[a]<cpus[b];
        });
        team_count=actual/int(pv);
        for(int i=0;i<team_count*pv;++i) {
          team_of[order[i]]=i/int(pv);
          rank_of[order[i]]=i%int(pv);
        }
      }
    }
    ScopedFTZ denormal_scope;
    std::unique_ptr<WorkerScratch> local_worker;
    if(!reuse_workspace)local_worker=std::make_unique<WorkerScratch>();
    WorkerScratch& scratch=reuse_workspace?reusable_worker:*local_worker;
    auto& prep=scratch.prep;
    auto& rows=scratch.row_work(RV);
    if(prep_mode!=0)scratch.private_prepared.ensure(prep_mode==1?1:W);
    Prepared* private_prep=scratch.private_prepared.data();
    Prepared* private_window=scratch.private_prepared.data();
    double prep_ns=0,consume_ns=0,wait_ns=0;
    ConsumeStats consume_stats;
    const double loop_start=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
    if(scope==0&&team_of[tid]>=0) {
      const int team=team_of[tid],rank=rank_of[tid];
      for(int64_t task=team;task<heads;task+=team_count) {
        const int64_t n=task/H;const int h=int(task%H);
        if(chunks[n]==0)continue;
        const int64_t total=chunks[n];
        float* state=sp+(int64_t(ip[n])*H+h)*D*D+int64_t(rank*RV)*D;
        if(prep_mode==1) {
          for(int64_t c=0;c<total;++c) {
            const int64_t start=int64_t(cp[n])+c*C;
            const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
            const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
            prepare(*private_prep,prep,qp,kp,gp,bet,start,m,h,H,qs,qh,ks,kh);
            if(profile)prep_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            const double t1=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
            consume(*private_prep,rows,op,state,vp,bet,start,m,h,rank*RV,RV,H,vs,vh,profile?&consume_stats:nullptr,0,int(cache_mode));
            if(profile)consume_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t1;
          }
        } else if(prep_mode==2) {
          // Private window: duplicate preparation, then consume in time order.
          for(int64_t first=0;first<total;first+=W) {
            const int wc=int(std::min<int64_t>(W,total-first));
            for(int c=0;c<wc;++c) {
              const int64_t start=int64_t(cp[n])+(first+c)*C;
              const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
              const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
              prepare(private_window[c],prep,qp,kp,gp,bet,start,m,h,H,qs,qh,ks,kh);
              if(profile)prep_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            }
            for(int c=0;c<wc;++c) {
              const int64_t start=int64_t(cp[n])+(first+c)*C;
              const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
              const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
              consume(private_window[c],rows,op,state,vp,bet,start,m,h,rank*RV,RV,H,vs,vh,profile?&consume_stats:nullptr,c==0?0:1,int(cache_mode));
              if(profile)consume_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            }
          }
        } else {
          for(int64_t first=0;first<total;first+=W) {
            const int wc=int(std::min<int64_t>(W,total-first));
            const int slot=int((first/W)&1);
            for(int c=rank;c<wc;c+=pv) {
              const int64_t start=int64_t(cp[n])+(first+c)*C;
              const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
              const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
              prepare(ws.data()[(team*2+slot)*W+c],prep,qp,kp,gp,bet,
                      start,m,h,H,qs,qh,ks,kh);
              if(profile)prep_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            }
            barriers[team].wait(int(pv),profile?&wait_ns:nullptr);
            for(int c=0;c<wc;++c) {
              const int64_t start=int64_t(cp[n])+(first+c)*C;
              const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
              const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
              consume(ws.data()[(team*2+slot)*W+c],rows,op,state,
                      vp,bet,start,m,h,rank*RV,RV,H,vs,vh,profile?&consume_stats:nullptr,c==0?0:1,int(cache_mode));
              if(profile)consume_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            }
          }
          // Both ranks finish this head before its buffers serve another head.
          barriers[team].wait(int(pv),profile?&wait_ns:nullptr);
        }
      }
    } else if(scope==1) {
      for(int64_t first=0;first<max_chunks;first+=W) {
        const int slot=int((first/W)&1);
        for(int64_t job=tid;job<heads*W;job+=actual) {
          const int64_t task=job/W;const int c=int(job%W);
          const int64_t n=task/H;const int h=int(task%H);
          if(first+c>=chunks[n])continue;
          const int64_t start=int64_t(cp[n])+(first+c)*C;
          const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
          const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
          prepare(ws.data()[(task*2+slot)*W+c],prep,qp,kp,gp,bet,
                  start,m,h,H,qs,qh,ks,kh);
          if(profile)prep_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
        }
        const double wb=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
#pragma omp barrier
        if(profile)wait_ns+=kda_cache_vecnorm_prefill::flow_stamp()-wb;
        for(int64_t job=tid;job<heads*pv;job+=actual) {
          const int64_t task=job/pv;const int rank=int(job%pv);
          const int64_t n=task/H;const int h=int(task%H);
          if(first>=chunks[n])continue;
          float* state=sp+(int64_t(ip[n])*H+h)*D*D+int64_t(rank*RV)*D;
          const int wc=int(std::min<int64_t>(W,chunks[n]-first));
          for(int c=0;c<wc;++c) {
            const int64_t start=int64_t(cp[n])+(first+c)*C;
            const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
            const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
            consume(ws.data()[(task*2+slot)*W+c],rows,op,state,
                    vp,bet,start,m,h,rank*RV,RV,H,vs,vh,profile?&consume_stats:nullptr,c==0?0:1,int(cache_mode));
            if(profile)consume_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
          }
        }
      }
    }
    at::native::cpublas::brgemm_release();
    if(profile) {
      double* row=metrics.data_ptr<double>()+tid*29;
      cpu_set_t affinity;CPU_ZERO(&affinity);sched_getaffinity(0,sizeof(affinity),&affinity);
      row[0]=cpu;row[1]=domain[tid];row[2]=team_of[tid];row[3]=rank_of[tid];
      row[4]=prep_ns*1e-6;row[5]=consume_ns*1e-6;row[6]=wait_ns*1e-6;
      row[7]=(kda_cache_vecnorm_prefill::flow_stamp()-loop_start)*1e-6;
      row[8]=CPU_COUNT(&affinity);
      for(int b=0;b<2;++b) { row[9+b*10]=consume_stats.count[b];
        for(int p=0;p<9;++p)row[10+b*10+p]=consume_stats.phase[b][p]*1e-6; }
    }
  }
  TORCH_CHECK(actual_workers==P,"OpenMP worker count differs from PyTorch thread budget");
  return {output,states,metrics};
}
Result prefill(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
               const at::Tensor& g,const at::Tensor& beta,const at::Tensor& states,
               const at::Tensor& indices,const at::Tensor& cu,
               int64_t chunk,int64_t pv,int64_t window,int64_t scope,
               int64_t prep_mode,int64_t output_mode,bool reuse_workspace,int64_t cache_mode) {
  auto r=execute(q,k,v,g,beta,states,indices,cu,
                 chunk,pv,window,scope,prep_mode,output_mode,reuse_workspace,false,cache_mode);
  return {std::get<0>(r),std::get<1>(r)};
}
FullResult profile_prefill(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
                           const at::Tensor& g,const at::Tensor& beta,const at::Tensor& states,
                           const at::Tensor& indices,const at::Tensor& cu,
                           int64_t chunk,int64_t pv,int64_t window,int64_t scope,
                           int64_t prep_mode,int64_t output_mode,bool reuse_workspace,int64_t cache_mode) {
  return execute(q,k,v,g,beta,states,indices,cu,
                 chunk,pv,window,scope,prep_mode,output_mode,reuse_workspace,true,cache_mode);
}
} // namespace kda_cw128
TORCH_LIBRARY(kda_cw128,m) {
  m.def("prefill(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor indices, Tensor cu, int chunk, int pv, int window, int scope, int prep_mode, int output_mode, bool reuse_workspace, int cache_mode) -> (Tensor, Tensor(a!))");
  m.def("profile_prefill(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor indices, Tensor cu, int chunk, int pv, int window, int scope, int prep_mode, int output_mode, bool reuse_workspace, int cache_mode) -> (Tensor, Tensor(a!), Tensor)");
}
TORCH_LIBRARY_IMPL(kda_cw128,CPU,m) {
  m.impl("prefill",kda_cw128::prefill);
  m.impl("profile_prefill",kda_cw128::profile_prefill);
}

namespace kda_cw128 {
int64_t growth() { return scratch_growths.load(std::memory_order_relaxed); }
int64_t prepared_bytes() { return sizeof(Prepared); }
}
TORCH_LIBRARY_FRAGMENT(kda_cw128,m) {
 m.def("growth() -> int");m.impl("growth",kda_cw128::growth);
 m.def("prepared_bytes() -> int");m.impl("prepared_bytes",kda_cw128::prepared_bytes);
}

namespace kda_state_io_reference {
using Result=std::tuple<at::Tensor,at::Tensor>;
Result prefill(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
 const at::Tensor& g,const at::Tensor& beta,const at::Tensor& state,
 const at::Tensor& idx,const at::Tensor& cu,int64_t C) {
 return kda_cache_vecnorm_prefill::window_prefill(q,k,v,g,beta,state,idx,cu,C,1,64);
}
}
TORCH_LIBRARY(kda_state_io_reference,m) {
m.def("prefill(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) state, Tensor idx, Tensor cu, int C) -> (Tensor, Tensor(a!))");
m.impl("prefill",torch::dispatch(c10::DispatchKey::CPU,TORCH_FN(kda_state_io_reference::prefill)));
}
