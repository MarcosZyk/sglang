// GPU-structured KDA CPU port. No project-tuned kernels are called.
// Default C=64 and BV=32 follow SGLang FLA/Triton. Standard CPUBlas pack/GEMM only.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/native/CPUBlas.h>
#include <ATen/cpu/vec/vec.h>
#include <ATen/cpu/vec/functional.h>
#include <torch/library.h>
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <tuple>
#include <vector>
#ifdef AMX_SECTION3_DIAG
#include <array>
#include <ctime>
#include <omp.h>
#endif

namespace kda_paper_gpu_v7 {
using BF=at::BFloat16;
constexpr int D=128, BV=32, OBV=64, SUB=16;
constexpr float SCALE=0.08838834764831845f;
struct FloatEnv {
 unsigned old;
 FloatEnv():old(_mm_getcsr()){_mm_setcsr(old|0x8040);}
 ~FloatEnv(){_mm_setcsr(old);}
};
struct Release {~Release(){at::native::cpublas::brgemm_release();}};
inline double stamp(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}

// Functional library adaptation of ordinary dense dots, including native BF16 inputs.
// Preserve native BF16 intermediates and use stock CPU reduction primitives.
// Both are portability adaptations; GPU work units and barriers are unchanged.
// Conversion and generic library packing are distinct operations, never fused
// into KDA's normalization/decay producer. No hand-coded SIMD/VNNI transpose.
struct Dense {
 std::vector<BF> a,a2,b,packed;
 void prepare_left(int M,int K,const float* A,int lda){
  a.resize(int64_t(M)*K);
  for(int i=0;i<M;++i)for(int k=0;k<K;++k)a[int64_t(i)*K+k]=BF(A[int64_t(i)*lda+k]);
 }
 void mm_prepared(int M,int N,int K,const float* B,int ldb,float* out,int ldc,bool add=false){
  TORCH_CHECK(at::native::cpublas::could_pack(at::kBFloat16),"CPUBlas BF16 packing unavailable");
  for(int j0=0;j0<N;j0+=64){
   int nb=std::min(64,N-j0);b.resize(int64_t(K)*nb);packed.resize(int64_t(K)*nb);
   for(int k=0;k<K;++k)for(int j=0;j<nb;++j)b[int64_t(k)*nb+j]=BF(B[int64_t(k)*ldb+j0+j]);
   at::native::cpublas::pack(K,nb,nb,nb,at::kBFloat16,at::kBFloat16,b.data(),packed.data());
   at::native::cpublas::brgemm(M,nb,K,K,nb,ldc,add,a.data(),packed.data(),out+j0);
  }
 }
 void mm(int M,int N,int K,const float* A,int lda,const float* B,int ldb,float* out,int ldc,bool add=false){
  prepare_left(M,K,A,lda);mm_prepared(M,N,K,B,ldb,out,ldc,add);
 }
 // The GPU uses one weighted K tile for its QK and KK dots. CPUBlas must pack
 // that tile, but the packed bytes can serve both products.
 void mm_pair(int M,int N,int K,const float* A1,int lda1,const float* A2,int lda2,
              const float* B,int ldb,float* out1,int ldc1,float* out2,int ldc2){
  a.resize(int64_t(M)*K);a2.resize(int64_t(M)*K);
  for(int i=0;i<M;++i)for(int k=0;k<K;++k){
   a[int64_t(i)*K+k]=BF(A1[int64_t(i)*lda1+k]);
   a2[int64_t(i)*K+k]=BF(A2[int64_t(i)*lda2+k]);
  }
  TORCH_CHECK(at::native::cpublas::could_pack(at::kBFloat16),"CPUBlas BF16 packing unavailable");
  for(int j0=0;j0<N;j0+=64){
   int nb=std::min(64,N-j0);b.resize(int64_t(K)*nb);packed.resize(int64_t(K)*nb);
   for(int k=0;k<K;++k)for(int j=0;j<nb;++j)b[int64_t(k)*nb+j]=BF(B[int64_t(k)*ldb+j0+j]);
   at::native::cpublas::pack(K,nb,nb,nb,at::kBFloat16,at::kBFloat16,b.data(),packed.data());
   at::native::cpublas::brgemm(M,nb,K,K,nb,ldc1,false,a.data(),packed.data(),out1+j0);
   at::native::cpublas::brgemm(M,nb,K,K,nb,ldc2,false,a2.data(),packed.data(),out2+j0);
  }
 }
 // Direct BF16 inputs preserve the GPU intermediate dtype. Stock library
 // packing is still done per dot; no KDA-aware packing, state blocking or
 // producer-consumer fusion is introduced by this generic primitive.
 void mm_bf(int M,int N,int K,const BF*A,int lda,const BF*B,int ldb,float*out,int ldc,bool add=false){
  TORCH_CHECK(at::native::cpublas::could_pack(at::kBFloat16),"CPUBlas BF16 packing unavailable");
  for(int j0=0;j0<N;j0+=64){
   int nb=std::min(64,N-j0);packed.resize(int64_t(K)*nb);
   at::native::cpublas::pack(K,nb,ldb,nb,at::kBFloat16,at::kBFloat16,B+j0,packed.data());
   at::native::cpublas::brgemm(M,nb,K,lda,nb,ldc,add,A,packed.data(),out+j0);
  }
 }
 // Mixed input adapter for an existing BF16 inverse and FP32 weighted
 // operand. Only the genuinely FP32 producer is rounded before the dot.
 void mm_bf_fp(int M,int N,int K,const BF*A,int lda,const float*B,int ldb,float*out,int ldc,bool add=false){
  TORCH_CHECK(at::native::cpublas::could_pack(at::kBFloat16),"CPUBlas BF16 packing unavailable");
  for(int j0=0;j0<N;j0+=64){
   int nb=std::min(64,N-j0);b.resize(int64_t(K)*nb);packed.resize(int64_t(K)*nb);
   for(int k=0;k<K;++k)for(int j=0;j<nb;++j)b[int64_t(k)*nb+j]=BF(B[int64_t(k)*ldb+j0+j]);
   at::native::cpublas::pack(K,nb,nb,nb,at::kBFloat16,at::kBFloat16,b.data(),packed.data());
   at::native::cpublas::brgemm(M,nb,K,lda,nb,ldc,add,A,packed.data(),out+j0);
  }
 }
 static void fp(int M,int N,int K,const float*A,int lda,const float*B,int ldb,float*out,int ldc,bool add=false){
  at::native::cpublas::brgemm(M,N,K,lda,ldb,ldc,add,A,B,out,false);
 }
};
// Generic ATen CPU elementwise primitive. No handwritten SIMD instructions,
// no producer-to-packed transformation, and no cross-phase KDA fusion.
inline void exp_row(float*out,const float*p,const float*base){
 float difference[D];
 for(int d=0;d<D;++d)difference[d]=p[d]-(base?base[d]:0.f);
 constexpr int W=at::vec::Vectorized<float>::size();
 for(int d=0;d<D;d+=W)at::vec::Vectorized<float>::loadu(difference+d).exp().store(out+d);
}
// The GPU fused diagonal path clamps log2 exponents to [-126,126] before
// factorization; use the equivalent natural-log range for the CPU FP32 dot.
inline void exp_row_clamped(float*out,const float*p,const float*base){
 float difference[D];
 constexpr float BOUND=87.33654475f;
 for(int d=0;d<D;++d)difference[d]=std::clamp(p[d]-base[d],-BOUND,BOUND);
 constexpr int W=at::vec::Vectorized<float>::size();
 for(int d=0;d<D;d+=W)at::vec::Vectorized<float>::loadu(difference+d).exp().store(out+d);
}
struct Chunk{int seq,start,length,ordinal;};
struct Shape {
 int64_t T,H,N;std::vector<Chunk> chunks;std::vector<int> offsets;
};
Shape check(const at::Tensor&q,const at::Tensor&k,const at::Tensor&v,const at::Tensor&g,const at::Tensor&beta,
            const at::Tensor&states,const at::Tensor&idx,const at::Tensor&cu,int C){
 TORCH_CHECK(C==16||C==32||C==64,"explicit chunk16/32/64; naive default is64");
 TORCH_CHECK(q.device().is_cpu()&&q.scalar_type()==at::kBFloat16&&q.dim()==3&&q.size(2)==D&&q.stride(2)==1,"CPU BF16 q[T,H,128]");
 for(auto*t:{&k,&v})TORCH_CHECK(t->device().is_cpu()&&t->scalar_type()==at::kBFloat16&&t->sizes()==q.sizes()&&t->stride(2)==1,"QKV shape/dtype");
 TORCH_CHECK(g.device().is_cpu()&&g.scalar_type()==at::kFloat&&g.sizes()==q.sizes()&&g.is_contiguous(),"activated FP32 log-gate[T,H,128]");
 TORCH_CHECK(beta.device().is_cpu()&&beta.scalar_type()==at::kFloat&&beta.dim()==2&&beta.size(0)==q.size(0)&&beta.size(1)==q.size(1)&&beta.is_contiguous(),"activated beta[T,H]");
 TORCH_CHECK(states.device().is_cpu()&&states.scalar_type()==at::kFloat&&states.dim()==4&&states.size(1)==q.size(1)&&states.size(2)==D&&states.size(3)==D&&states.is_contiguous(),"FP32 states[slot,H,V,K]");
 TORCH_CHECK(idx.device().is_cpu()&&cu.device().is_cpu()&&idx.scalar_type()==at::kInt&&cu.scalar_type()==at::kInt&&idx.dim()==1&&cu.dim()==1&&idx.is_contiguous()&&cu.is_contiguous()&&cu.numel()==idx.numel()+1,"int32 idx/cu");
 auto ip=idx.data_ptr<int>(),cp=cu.data_ptr<int>();
 TORCH_CHECK(cp[0]==0&&cp[idx.numel()]==q.size(0),"cu covers input");
 Shape s{q.size(0),q.size(1),idx.numel(),{},std::vector<int>(idx.numel()+1)};
 for(int n=0;n<s.N;++n){
  TORCH_CHECK(ip[n]>=-1&&ip[n]<states.size(0)&&cp[n]<=cp[n+1],"valid state slot and lengths");
  for(int j=0;j<n;++j)TORCH_CHECK(ip[n]<0||ip[j]!=ip[n],"independent state slots");
  s.offsets[n]=s.chunks.size();
  for(int start=cp[n],j=0;start<cp[n+1];start+=C,++j)s.chunks.push_back({n,start,std::min(C,cp[n+1]-start),j});
 }
 s.offsets[s.N]=s.chunks.size();return s;
}
std::atomic<int64_t> workspace_growth{0};
std::atomic<int64_t> workspace_initialized_bytes{0};
// Retain constructed elements as well as capacity. Shrink-then-grow resize
// value-initializes large arrays even when no allocation occurs.
template<class T> inline void grow_buffer(std::vector<T>&buffer,int64_t required){
 if(int64_t(buffer.size())<required){
  const int64_t added=required-int64_t(buffer.size());
  buffer.resize(required);
  workspace_initialized_bytes.fetch_add(added*sizeof(T),std::memory_order_relaxed);
 }
}
#ifdef AMX_SECTION3_DIAG
// Diagnostic-only clocks. Each original parallel region and math path is retained.
struct alignas(64) SplitClock {double gram=0,inverse=0,uz=0,kend=0;};
thread_local std::array<SplitClock,128> split_clocks{};
thread_local std::array<double,11> last_stage{}; // mark0..7, zero, body, outside-stage remainder
inline double cpu_stamp(){
 timespec t{};clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);
 return double(t.tv_sec)+double(t.tv_nsec)*1e-9;
}
#endif
struct Work {
 int64_t T=-1,H=-1,NT=-1;int C=-1;bool owns_prefix=true;
 std::vector<BF> qn,kn,F,inv,U,Z,Kend,delta,snap;
 std::vector<float> prefix,diag;
 void size(const Shape&s,int chunk,bool make_prefix=true){
  int64_t nt=s.chunks.size();
  if(T==s.T&&H==s.H&&NT==nt&&C==chunk&&owns_prefix==make_prefix)return;
  const auto before=qn.capacity()+kn.capacity()+F.capacity()+inv.capacity()+U.capacity()+Z.capacity()+Kend.capacity()+delta.capacity()+snap.capacity()+prefix.capacity()+diag.capacity();
  T=s.T;H=s.H;NT=nt;C=chunk;owns_prefix=make_prefix;
  grow_buffer(qn,T*H*D);grow_buffer(kn,T*H*D);
  int64_t rows=NT*H*C*D;
  if(make_prefix)grow_buffer(prefix,rows);
  grow_buffer(U,rows);grow_buffer(Z,rows);grow_buffer(Kend,rows);grow_buffer(delta,rows);
  grow_buffer(F,NT*H*C*C);
  if(NT*H>256)grow_buffer(inv,NT*H*C*C);
  grow_buffer(diag,NT*H*C*SUB);grow_buffer(snap,NT*H*D*D);
  const auto after=qn.capacity()+kn.capacity()+F.capacity()+inv.capacity()+U.capacity()+Z.capacity()+Kend.capacity()+delta.capacity()+snap.capacity()+prefix.capacity()+diag.capacity();
  if(after>before)workspace_growth.fetch_add(1,std::memory_order_relaxed);
 }
};
thread_local std::unique_ptr<Work> cached;
// tl.sum reductions map to generic ATen reduction primitives. This is the
// library CPU counterpart of a GPU reduction, not a hand-written state kernel.
inline float square_sum(const BF*p){
 return at::vec::map_reduce_all<BF>([](auto x){return x*x;},[](auto a,auto b){return a+b;},p,D);
}
// The reduction above is already AVX-512 in the ATen BF16 specialization.
// Preserve its FP32 result and BF16 rounding while vectorizing the scale/store.
inline void scale_to_bf16(BF*dst,const BF*src,float scale){
 const __m512 factor=_mm512_set1_ps(scale);
 for(int d=0;d<D;d+=16){
  __m256i bits=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src+d));
  __m512 input=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bits),16));
  __m256i rounded=(__m256i)_mm512_cvtneps_pbh(_mm512_mul_ps(input,factor));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+d),rounded);
 }
}
inline float dot_row(const float*a,const float*b){
 return at::vec::map2_reduce_all<float>([](auto x,auto y){return x*y;},[](auto x,auto y){return x+y;},a,b,D);
}
inline void normalize(float* qn,float*kn,const BF*q,const BF*k){
 float qs=1e-6f+square_sum(q),ks=1e-6f+square_sum(k);
 for(int d=0;d<D;++d){qn[d]=float(q[d]);kn[d]=float(k[d]);}
 float a=1/std::sqrt(qs),b=1/std::sqrt(ks);
 for(int d=0;d<D;++d){qn[d]*=a;kn[d]*=b;}
}
inline std::vector<double> prefill(const Shape&s,Work&w,const at::Tensor&q,const at::Tensor&k,const at::Tensor&v,
 const at::Tensor&g,const at::Tensor&beta,const at::Tensor&states,const at::Tensor&idx,at::Tensor&out,int C,bool profiling,bool prepared_prefix,bool safe_gate){
 const auto qp=q.data_ptr<BF>(),kp=k.data_ptr<BF>(),vp=v.data_ptr<BF>();
 const auto gp=g.data_ptr<float>(),bp=beta.data_ptr<float>();const auto ip=idx.data_ptr<int>();
 float*owned_prefix=w.prefix.data();
 auto sp=states.data_ptr<float>();auto op=out.data_ptr<BF>();
 const int64_t H=s.H,NT=s.chunks.size();
 struct PrefixView {
  const float*base;int64_t stride;
  const float*row(int i)const{return base+int64_t(i)*stride;}
 };
 auto prefix_view=[&](int64_t job)->PrefixView{
  auto c=s.chunks[job/H];int h=job%H;
  return prepared_prefix?
    PrefixView{gp+(int64_t(c.start)*H+h)*D,H*D}:
    PrefixView{owned_prefix+job*C*D,D};
 };
 const int64_t qs=q.stride(0),qh=q.stride(1),ks=k.stride(0),kh=k.stride(1),vs=v.stride(0),vh=v.stride(1);
 // Exact SGLang v0.5.23 decision for packed B=1 varlen input. This is a GPU
 // policy inherited unchanged, never an AMX-dependent fusion choice.
 const bool small_grid=NT*H<=256;
#ifdef AMX_SECTION3_DIAG
 auto* diagnostic=split_clocks.data();
#endif
 std::vector<double> times(profiling?8:0);double begin=profiling?stamp():0;
 auto mark=[&](int phase){if(profiling){times[phase]=stamp()-begin;begin=stamp();}};
 // q/k are distinct l2norm_fwd calls in the GPU entry point.
 at::parallel_for(0,s.T*H,0,[&](int64_t lo,int64_t hi){
  FloatEnv f;
  for(auto job=lo;job<hi;++job){
   int64_t t=job/H,h=job%H;auto src=qp+t*qs+h*qh;float sum=1e-6f+square_sum(src);
   float scale=1.f/std::sqrt(sum);
   scale_to_bf16(w.qn.data()+job*D,src,scale);
  }
 });mark(0);
 at::parallel_for(0,s.T*H,0,[&](int64_t lo,int64_t hi){
  FloatEnv f;
  for(auto job=lo;job<hi;++job){
   int64_t t=job/H,h=job%H;auto src=kp+t*ks+h*kh;float sum=1e-6f+square_sum(src);
   float scale=1.f/std::sqrt(sum);
   scale_to_bf16(w.kn.data()+job*D,src,scale);
  }
 });mark(1);
 // The unified operator may supply the already activated chunk prefix.
 // In that path the only global FP32 gate result is the GPU-equivalent prefix.
 if(!prepared_prefix)at::parallel_for(0,NT*H,0,[&](int64_t lo,int64_t hi){
  FloatEnv f;
  for(auto job=lo;job<hi;++job){auto c=s.chunks[job/H];int h=job%H;float*p=owned_prefix+job*C*D;
   for(int i=0;i<C;++i)for(int d=0;d<D;++d)p[i*D+d]=i<c.length?gp[(int64_t(c.start+i)*H+h)*D+d]+(i?p[(i-1)*D+d]:0.f):0.f;
  }
 });mark(2);
 auto diagonal_row=[&](int64_t ch,int i){
  auto c=s.chunks[ch/H];int h=ch%H;auto pre=prefix_view(ch);
  auto dest=w.diag.data()+ch*C*SUB+i*SUB;std::fill(dest,dest+SUB,0.f);
  auto frow=w.F.data()+ch*C*C+i*C;std::fill(frow,frow+C,BF(0.f));
  if(i>=c.length)return;
  const auto qi=w.qn.data()+(int64_t(c.start+i)*H+h)*D;
  const auto ki=w.kn.data()+(int64_t(c.start+i)*H+h)*D;
  float weighted[D],weighted_key[D],ki_beta[D],qi_float[D];const int i0=(i/SUB)*SUB;
  for(int d=0;d<D;++d){ki_beta[d]=float(ki[d])*bp[int64_t(c.start+i)*H+h];qi_float[d]=float(qi[d]);}
  for(int j=i0;j<=i;++j){
   exp_row(weighted,pre.row(i),pre.row(j));
   auto kj=w.kn.data()+(int64_t(c.start+j)*H+h)*D;
   for(int d=0;d<D;++d)weighted_key[d]=float(kj[d])*weighted[d];
   float x=dot_row(ki_beta,weighted_key),y=dot_row(qi_float,weighted_key);
   dest[j-i0]=i>j?x:0.f;frow[j]=BF(y*SCALE);
  }
 };
 // GPU fused/safe diagonal uses two FP32 16x16 dots with the same
 // factored weighted-key tile; safe large-grid stores its local inverse.
 auto diagonal_tile=[&](int64_t job,int i0,bool preinvert){
  auto c=s.chunks[job/H];int h=job%H;auto pre=prefix_view(job);
  float qtile[SUB*D],ktile[SUB*D],right[D*SUB],aq[SUB*SUB],ak[SUB*SUB];
  float e[D],lower[SUB*SUB]={},inverse[SUB*SUB]={};
  for(int i=0;i<SUB;++i){
   const int ii=i0+i;const bool valid=ii<c.length;
   if(valid)exp_row_clamped(e,pre.row(ii),pre.row(i0));
   for(int d=0;d<D;++d){
    const int64_t off=(int64_t(c.start+ii)*H+h)*D+d;
    qtile[i*D+d]=valid?float(w.qn[off])*e[d]:0.f;
    ktile[i*D+d]=valid?float(w.kn[off])*e[d]:0.f;
   }
  }
  for(int j=0;j<SUB;++j){
   const int jj=i0+j;const bool valid=jj<c.length;
   if(valid)exp_row_clamped(e,pre.row(i0),pre.row(jj));
   for(int d=0;d<D;++d){
    const int64_t off=(int64_t(c.start+jj)*H+h)*D+d;
    right[d*SUB+j]=valid?float(w.kn[off])*e[d]:0.f;
   }
  }
  Dense::fp(SUB,SUB,D,qtile,D,right,SUB,aq,SUB);
  Dense::fp(SUB,SUB,D,ktile,D,right,SUB,ak,SUB);
  for(int i=0;i<SUB;++i){
   const int ii=i0+i;
   auto frow=w.F.data()+job*C*C+ii*C;
   std::fill(frow,frow+C,BF(0.f));
   for(int j=0;j<SUB;++j){
    const int jj=i0+j;
    frow[jj]=BF(ii<c.length&&jj<c.length&&i>=j?aq[i*SUB+j]*SCALE:0.f);
    lower[i*SUB+j]=ii<c.length&&jj<c.length&&i>j?
      bp[int64_t(c.start+ii)*H+h]*ak[i*SUB+j]:0.f;
   }
  }
  if(preinvert)for(int i=0;i<SUB;++i){
   inverse[i*SUB+i]=1.f;
   for(int j=0;j<i;++j){
    float sum=0.f;
    for(int a=j;a<i;++a)sum+=lower[i*SUB+a]*inverse[a*SUB+j];
    inverse[i*SUB+j]=-sum;
   }
  }
  for(int i=0;i<SUB;++i){
   float*row=w.diag.data()+job*C*SUB+(i0+i)*SUB;
   for(int j=0;j<SUB;++j)row[j]=preinvert?inverse[i*SUB+j]:lower[i*SUB+j];
  }
 };
 // Match the non-safe-gate GPU token-parallel diagonal stage. One row/head
 // is a program; no chunk-local whole-head scheduler is introduced.
 if(!small_grid){
  if(safe_gate)at::parallel_for(0,NT*H*(C/SUB),0,[&](int64_t lo,int64_t hi){
   FloatEnv f;Release release;
   for(auto job=lo;job<hi;++job)diagonal_tile(job/(C/SUB),(job%(C/SUB))*SUB,true);
  });
  else at::parallel_for(0,NT*H*C,0,[&](int64_t lo,int64_t hi){
   FloatEnv f;
   for(auto job=lo;job<hi;++job)diagonal_row(job/C,job%C);
  });
 }mark(3);
 struct RecomputeScratch {
  std::vector<float> bv,bk,tmp;
  explicit RecomputeScratch(int chunk):bv(chunk*D),bk(chunk*D),tmp(chunk*D){}
 };
 auto recompute=[&](int64_t job,const float* inverse,const BF* inverse_bf,Dense&mm,RecomputeScratch&scratch){
  auto c=s.chunks[job/H];int h=job%H;auto pre=prefix_view(job);
  auto&bv=scratch.bv;auto&bk=scratch.bk;auto&tmp=scratch.tmp;float eg[D],end[D];
#ifdef AMX_SECTION3_DIAG
  const double uz_started=cpu_stamp();
#endif
  for(int i=0;i<C;++i){
   if(i<c.length)exp_row(eg,pre.row(i),nullptr);
   for(int d=0;d<D;++d){
    const float b=i<c.length?bp[int64_t(c.start+i)*H+h]:0.f;
    bv[i*D+d]=i<c.length?float(vp[int64_t(c.start+i)*vs+h*vh+d])*b:0.f;
    bk[i*D+d]=i<c.length?float(w.kn[(int64_t(c.start+i)*H+h)*D+d])*b*eg[d]:0.f;
   }
  }
  // GPU rounds A_inv and beta-weighted operands independently before dot.
  // Multiplying beta into the inverse is a different computation and is not
  // used in this port.
  if(!inverse_bf)mm.prepare_left(C,C,inverse,C);
  if(inverse_bf)mm.mm_bf_fp(C,D,C,inverse_bf,C,bv.data(),D,tmp.data(),D);
  else mm.mm_prepared(C,D,C,bv.data(),D,tmp.data(),D);
  for(int i=0;i<C*D;++i)w.U[job*C*D+i]=BF(tmp[i]);
  if(inverse_bf)mm.mm_bf_fp(C,D,C,inverse_bf,C,bk.data(),D,tmp.data(),D);
  else mm.mm_prepared(C,D,C,bk.data(),D,tmp.data(),D);
  for(int i=0;i<C*D;++i)w.Z[job*C*D+i]=BF(tmp[i]);
#ifdef AMX_SECTION3_DIAG
  const double kend_started=cpu_stamp();
  diagnostic[omp_get_thread_num()].uz+=kend_started-uz_started;
#endif
  for(int i=0;i<C;++i){
   if(i<c.length)exp_row(end,pre.row(c.length-1),pre.row(i));
   for(int d=0;d<D;++d)w.Kend[job*C*D+i*D+d]=BF(i<c.length?float(w.kn[(int64_t(c.start+i)*H+h)*D+d])*end[d]:0.f);
  }
#ifdef AMX_SECTION3_DIAG
  diagnostic[omp_get_thread_num()].kend+=cpu_stamp()-kend_started;
#endif
 };
 // GPU chunk/head inter coefficients and 16-block inverse. Full inverse
 // construction is retained; no state-dependent residual solve is imported.
 at::parallel_for(0,NT*H,0,[&](int64_t lo,int64_t hi){
  FloatEnv f;Release release;Dense mm;RecomputeScratch scratch(C);
  std::vector<float> L(C*C),M(C*C);
  float ka[SUB*D],qa[SUB*D],kb[D*SUB],ak[SUB*SUB],aq[SUB*SUB],eg[D],temp[SUB*SUB],sum[SUB*SUB];
  for(auto job=lo;job<hi;++job){
   auto c=s.chunks[job/H];int h=job%H;auto pre=prefix_view(job);
#ifdef AMX_SECTION3_DIAG
   const double gram_started=cpu_stamp();
#endif
   std::fill(L.begin(),L.end(),0.f);std::fill(M.begin(),M.end(),0.f);
   if(small_grid)for(int i0=0;i0<C;i0+=SUB)diagonal_tile(job,i0,false);
   if(safe_gate&&!small_grid)
    for(int i=0;i<C;++i)for(int j=0;j<SUB;++j)
     M[i*C+(i/SUB)*SUB+j]=w.diag[job*C*SUB+i*SUB+j];
   else
    for(int i=0;i<C;++i)for(int j=0;j<SUB;++j)
     L[i*C+(i/SUB)*SUB+j]=w.diag[job*C*SUB+i*SUB+j];
   for(int i0=SUB;i0<c.length;i0+=SUB){
    for(int i=0;i<SUB;++i){
     if(i0+i<c.length)exp_row(eg,pre.row(i0+i),pre.row(i0));
     for(int d=0;d<D;++d){
      ka[i*D+d]=i0+i<c.length?float(w.kn[(int64_t(c.start+i0+i)*H+h)*D+d])*eg[d]:0.f;
      qa[i*D+d]=i0+i<c.length?float(w.qn[(int64_t(c.start+i0+i)*H+h)*D+d])*eg[d]:0.f;
     }
    }
    for(int j0=0;j0<i0;j0+=SUB){
     for(int j=0;j<SUB;++j){
      exp_row(eg,pre.row(i0),pre.row(j0+j));
      for(int d=0;d<D;++d)kb[d*SUB+j]=float(w.kn[(int64_t(c.start+j0+j)*H+h)*D+d])*eg[d];
     }
     mm.mm_pair(SUB,SUB,D,ka,D,qa,D,kb,SUB,ak,SUB,aq,SUB);
     for(int i=0;i<SUB;++i)for(int j=0;j<SUB;++j){
      const int ii=i0+i,jj=j0+j;
      L[ii*C+jj]=ii<c.length?bp[int64_t(c.start+ii)*H+h]*ak[i*SUB+j]:0.f;
      w.F[job*C*C+ii*C+jj]=BF(ii<c.length?aq[i*SUB+j]*SCALE:0.f);
     }
    }
   }
#ifdef AMX_SECTION3_DIAG
   const double inverse_started=cpu_stamp();
   diagnostic[omp_get_thread_num()].gram+=inverse_started-gram_started;
#endif
   // Diagonal 16x16 unit-lower inverses (the GPU's forward substitution).
   if(!(safe_gate&&!small_grid))for(int i0=0;i0<C;i0+=SUB)for(int i=0;i<SUB;++i){
    int ii=i0+i;M[ii*C+ii]=1.f;
    for(int j=0;j<i;++j){int jj=i0+j;float z=0.f;
     for(int a=jj;a<ii;++a)z+=L[ii*C+a]*M[a*C+jj];
     M[ii*C+jj]=-z;
    }
   }
   // Block identity: M_ij=-M_ii*sum_{a=j}^{i-1}(L_ia*M_aj).
   // These are ordinary FP32 dots, exactly the GPU merged-inverse dependency;
   // this is not our AMX residual or triangular packing redesign.
   for(int i0=SUB;i0<C;i0+=SUB)for(int j0=0;j0<i0;j0+=SUB){
    std::fill(sum,sum+SUB*SUB,0.f);
    for(int a0=j0;a0<i0;a0+=SUB)Dense::fp(SUB,SUB,SUB,L.data()+i0*C+a0,C,M.data()+a0*C+j0,C,sum,SUB,a0!=j0);
    Dense::fp(SUB,SUB,SUB,M.data()+i0*C+i0,C,sum,SUB,temp,SUB);
    for(int i=0;i<SUB;++i)for(int j=0;j<SUB;++j)M[(i0+i)*C+j0+j]=-temp[i*SUB+j];
   }
   if(small_grid)recompute(job,M.data(),nullptr,mm,scratch);
   else for(int i=0;i<C*C;++i)w.inv[job*C*C+i]=BF(M[i]);
#ifdef AMX_SECTION3_DIAG
   diagnostic[omp_get_thread_num()].inverse+=cpu_stamp()-inverse_started;
#endif
  }
 });mark(4);
 // Large-grid GPU path materializes BF16 Akk, then launches recompute.
 if(!small_grid){
  at::parallel_for(0,NT*H,0,[&](int64_t lo,int64_t hi){
   FloatEnv f;Release release;Dense mm;RecomputeScratch scratch(C);
   for(auto job=lo;job<hi;++job)recompute(job,nullptr,w.inv.data()+job*C*C,mm,scratch);
  });
 }mark(5);
 // GPU state grid: (value tile, sequence*head), each program traverses chunks.
 at::parallel_for(0,s.N*H*(D/BV),0,[&](int64_t lo,int64_t hi){
  FloatEnv f;Release release;Dense mm;
  std::vector<float> live(BV*D),pred(C*BV);
  std::vector<BF> st(D*BV),dt(BV*C);
  for(auto job=lo;job<hi;++job){
   int iv=job%(D/BV);int64_t nh=job/(D/BV);int n=nh/H,h=nh%H;if(ip[n]<0)continue;
   float*state=sp+(int64_t(ip[n])*H+h)*D*D+iv*BV*D;
   std::copy(state,state+BV*D,live.begin());
   for(int ci=s.offsets[n];ci<s.offsets[n+1];++ci){
    int64_t ch=int64_t(ci)*H+h;auto c=s.chunks[ci];auto pre=prefix_view(ch);
    for(int i=0;i<BV*D;++i)w.snap[ch*D*D+iv*BV*D+i]=BF(live[i]);
    for(int k=0;k<D;++k)for(int v=0;v<BV;++v)st[k*BV+v]=BF(live[v*D+k]);
    mm.mm_bf(C,BV,D,w.Z.data()+ch*C*D,D,st.data(),BV,pred.data(),BV);
    for(int i=0;i<C;++i)for(int v=0;v<BV;++v){
     float delta=i<c.length?float(w.U[ch*C*D+i*D+iv*BV+v])-pred[i*BV+v]:0;
     auto bdelta=BF(delta);w.delta[ch*C*D+i*D+iv*BV+v]=bdelta;dt[v*C+i]=bdelta;
    }
    float decay[D];exp_row(decay,pre.row(c.length-1),nullptr);
    for(int v=0;v<BV;++v)for(int k=0;k<D;++k)live[v*D+k]*=decay[k];
    mm.mm_bf(BV,D,C,dt.data(),C,w.Kend.data()+ch*C*D,D,live.data(),D,true);
   }
   std::copy(live.begin(),live.end(),state);
  }
 });
 mark(6);
 // GPU independent output grid: (value tile, chunk, head).
 at::parallel_for(0,NT*H*(D/OBV),0,[&](int64_t lo,int64_t hi){
  FloatEnv f;Release release;Dense mm;
  std::vector<BF> qg(C*D),st(D*OBV);
  std::vector<float> result(C*OBV);float eg[D];
  for(auto job=lo;job<hi;++job){
   int iv=job%(D/OBV);int64_t ch=job/(D/OBV);auto c=s.chunks[ch/H];int h=ch%H;
   if(ip[c.seq]<0)continue;auto pre=prefix_view(ch);
   for(int i=0;i<C;++i){
    if(i<c.length)exp_row(eg,pre.row(i),nullptr);
    for(int d=0;d<D;++d)qg[i*D+d]=BF(i<c.length?float(BF(float(w.qn[(int64_t(c.start+i)*H+h)*D+d])*SCALE))*eg[d]:0.f);
   }
   for(int k=0;k<D;++k)for(int v=0;v<OBV;++v)st[k*OBV+v]=w.snap[ch*D*D+(iv*OBV+v)*D+k];
   mm.mm_bf(C,OBV,D,qg.data(),D,st.data(),OBV,result.data(),OBV);
   mm.mm_bf(C,OBV,C,w.F.data()+ch*C*C,C,w.delta.data()+ch*C*D+iv*OBV,D,result.data(),OBV,true);
   for(int i=0;i<c.length;++i)for(int v=0;v<OBV;++v)op[(int64_t(c.start+i)*H+h)*D+iv*OBV+v]=BF(result[i*OBV+v]);
  }
 });
 mark(7);
 return times;
}
inline void decode(const Shape&s,const at::Tensor&q,const at::Tensor&k,const at::Tensor&v,const at::Tensor&g,
 const at::Tensor&beta,const at::Tensor&states,const at::Tensor&idx,const at::Tensor&cu,at::Tensor&out){
 auto qp=q.data_ptr<BF>(),kp=k.data_ptr<BF>(),vp=v.data_ptr<BF>();auto gp=g.data_ptr<float>(),bp=beta.data_ptr<float>(),sp=states.data_ptr<float>();auto ip=idx.data_ptr<int>(),cp=cu.data_ptr<int>();auto op=out.data_ptr<BF>();
 at::parallel_for(0,s.N*s.H*(D/BV),0,[&](int64_t lo,int64_t hi){
  FloatEnv env;std::vector<float> tile(BV*D);float nq[D],nk[D],alpha[D],delta[BV],result[BV];
  for(auto job=lo;job<hi;++job){
   int iv=job%(D/BV);int64_t nh=job/(D/BV);int n=nh/s.H,h=nh%s.H;if(ip[n]<0)continue;
   float*state=sp+(int64_t(ip[n])*s.H+h)*D*D+iv*BV*D;
   std::copy(state,state+BV*D,tile.begin());
   for(int t=cp[n];t<cp[n+1];++t){
    normalize(nq,nk,qp+int64_t(t)*q.stride(0)+h*q.stride(1),kp+int64_t(t)*k.stride(0)+h*k.stride(1));
    exp_row(alpha,gp+(int64_t(t)*s.H+h)*D,nullptr);
    for(int d=0;d<D;++d)nq[d]*=SCALE;
    for(int v=0;v<BV;++v)for(int d=0;d<D;++d)tile[v*D+d]*=alpha[d];
    for(int vv=0;vv<BV;++vv){float z=dot_row(tile.data()+vv*D,nk);delta[vv]=bp[int64_t(t)*s.H+h]*(float(vp[int64_t(t)*v.stride(0)+h*v.stride(1)+iv*BV+vv])-z);}
    for(int vv=0;vv<BV;++vv)for(int d=0;d<D;++d)tile[vv*D+d]+=delta[vv]*nk[d];
    for(int vv=0;vv<BV;++vv)result[vv]=dot_row(tile.data()+vv*D,nq);
    for(int vv=0;vv<BV;++vv)op[(int64_t(t)*s.H+h)*D+iv*BV+vv]=BF(result[vv]);
   }
   std::copy(tile.begin(),tile.end(),state);
  }
 });
}
using Result=std::tuple<at::Tensor,at::Tensor,c10::optional<at::Tensor>>;
Result run(const at::Tensor&q,const at::Tensor&k,const at::Tensor&v,const at::Tensor&g,const at::Tensor&beta,
 const at::Tensor&states,const at::Tensor&idx,const at::Tensor&cu,int64_t chunk,bool reuse,bool profiling,bool force_prefill){
 auto s=check(q,k,v,g,beta,states,idx,cu,chunk);auto output=at::zeros(q.sizes(),q.options());
 bool short_call=!force_prefill;auto cp=cu.data_ptr<int>();for(int n=0;n<s.N;++n)short_call=short_call&&(cp[n+1]-cp[n]<=1);
 std::vector<double> times(profiling?8:0);
 if(short_call){double begin=profiling?stamp():0;decode(s,q,k,v,g,beta,states,idx,cu,output);if(profiling)times[6]=stamp()-begin;}
 else{
  std::unique_ptr<Work> fresh;
  if(reuse){if(!cached)cached=std::make_unique<Work>();}else fresh=std::make_unique<Work>();
  Work&w=reuse?*cached:*fresh;w.size(s,chunk,true);times=prefill(s,w,q,k,v,g,beta,states,idx,output,chunk,profiling,false,false);
 }
 c10::optional<at::Tensor> stats;
 if(profiling)stats=at::tensor(times,at::TensorOptions().dtype(at::kDouble));
 return {output,states,stats};
}
std::tuple<at::Tensor,at::Tensor> core(const at::Tensor&q,const at::Tensor&k,const at::Tensor&v,const at::Tensor&g,const at::Tensor&beta,
 const at::Tensor&states,const at::Tensor&idx,const at::Tensor&cu,int64_t chunk,bool reuse,bool force_prefill){
 auto result=run(q,k,v,g,beta,states,idx,cu,chunk,reuse,false,force_prefill);
 return {std::get<0>(result),std::get<1>(result)};
}
Result core_prefill_prefix(
 const at::Tensor&q,const at::Tensor&k,const at::Tensor&v,const at::Tensor&prefix,
 const at::Tensor&beta,const at::Tensor&states,const at::Tensor&idx,const at::Tensor&cu,
 int64_t chunk,bool reuse,bool safe_gate,bool profiling){
 auto s=check(q,k,v,prefix,beta,states,idx,cu,chunk);
 auto output=at::zeros(q.sizes(),q.options());
 std::unique_ptr<Work> fresh;
 if(reuse){if(!cached)cached=std::make_unique<Work>();}else fresh=std::make_unique<Work>();
 Work&w=reuse?*cached:*fresh;w.size(s,chunk,false);
 auto times=prefill(s,w,q,k,v,prefix,beta,states,idx,output,chunk,profiling,true,safe_gate);
 c10::optional<at::Tensor> stats;
 if(profiling)stats=at::tensor(times,at::TensorOptions().dtype(at::kDouble));
 return {output,states,stats};
}
// Opt-in C++ body clock with caller-owned output, matching N/A run_out.
// Reuse the canonical GPU-flow math, workspace and safe/large-grid policy.
// The chunk prefix is prepared by the upstream gate stage, as in serving.
std::tuple<at::Tensor,at::Tensor,double> run_out(
 const at::Tensor&q,const at::Tensor&k,const at::Tensor&v,const at::Tensor&prefix,
 const at::Tensor&beta,const at::Tensor&states,const at::Tensor&idx,const at::Tensor&cu,
 const at::Tensor&output,int64_t chunk,bool safe_gate) {
 const auto started=std::chrono::steady_clock::now();
#ifdef AMX_SECTION3_DIAG
 split_clocks.fill(SplitClock{});
 TORCH_CHECK(at::get_num_threads()<=128,"diagnostic team <=128");
#endif
 auto s=check(q,k,v,prefix,beta,states,idx,cu,chunk);
 TORCH_CHECK(output.device().is_cpu()&&output.scalar_type()==at::kBFloat16&&
   output.sizes()==q.sizes()&&output.is_contiguous(),"caller BF16 output");
 TORCH_CHECK(!output.is_alias_of(q)&&!output.is_alias_of(k)&&!output.is_alias_of(v),"output alias");
#ifdef AMX_SECTION3_DIAG
 const double zero_started=stamp();
#endif
 output.zero_();
#ifdef AMX_SECTION3_DIAG
 last_stage[8]=stamp()-zero_started;
#endif
 if(!cached)cached=std::make_unique<Work>();
 auto& w=*cached;w.size(s,chunk,false);
 auto out=output;
#ifdef AMX_SECTION3_DIAG
 TORCH_CHECK(s.chunks.size()*s.H>256&&!safe_gate,"Section3 main profile: large-grid/non-safe");
 auto phase=prefill(s,w,q,k,v,prefix,beta,states,idx,out,chunk,true,true,safe_gate);
 for(int i=0;i<8;++i)last_stage[i]=phase[i];
#else
 prefill(s,w,q,k,v,prefix,beta,states,idx,out,chunk,false,true,safe_gate);
#endif
 const double ms=std::chrono::duration<double,std::milli>(
   std::chrono::steady_clock::now()-started).count();
#ifdef AMX_SECTION3_DIAG
 last_stage[9]=ms*1e-3;last_stage[10]=last_stage[9]-last_stage[8];
 for(int i=0;i<8;++i)last_stage[10]-=last_stage[i];
#endif
 return {output,states,ms};
}
at::Tensor dense_bf_test(const at::Tensor&a,const at::Tensor&b,const at::Tensor&initial,bool add){
 TORCH_CHECK(a.device().is_cpu()&&b.device().is_cpu()&&initial.device().is_cpu()&&a.dim()==2&&b.dim()==2&&a.size(1)==b.size(0)&&a.scalar_type()==at::kBFloat16&&b.scalar_type()==at::kBFloat16&&a.stride(1)==1&&b.stride(1)==1,"BF16 row-strided matrices");
 TORCH_CHECK(initial.scalar_type()==at::kFloat&&initial.dim()==2&&initial.size(0)==a.size(0)&&initial.size(1)==b.size(1),"FP32 initial matrix");
 auto out=initial.clone();Dense mm;Release release;mm.mm_bf(a.size(0),b.size(1),a.size(1),a.data_ptr<BF>(),a.stride(0),b.data_ptr<BF>(),b.stride(0),out.data_ptr<float>(),out.stride(0),add);return out;
}
at::Tensor dense_test(const at::Tensor&a,const at::Tensor&b){
 TORCH_CHECK(a.dim()==2&&b.dim()==2&&a.size(1)==b.size(0)&&a.scalar_type()==at::kFloat&&b.scalar_type()==at::kFloat&&a.is_contiguous()&&b.is_contiguous(),"FP32 matrices");
 auto out=at::empty({a.size(0),b.size(1)},a.options());Dense mm;Release release;mm.mm(a.size(0),b.size(1),a.size(1),a.data_ptr<float>(),a.size(1),b.data_ptr<float>(),b.size(1),out.data_ptr<float>(),b.size(1));return out;
}
}
TORCH_LIBRARY(kda_paper_gpu_v7,m){
#ifdef AMX_SECTION3_DIAG
 m.def("stage_clocks() -> float[]", [](){
   std::vector<double> r(kda_paper_gpu_v7::last_stage.begin(),kda_paper_gpu_v7::last_stage.end());
   double gram=0,inverse=0,uz=0,kend=0;
   for(auto x:kda_paper_gpu_v7::split_clocks){gram+=x.gram;inverse+=x.inverse;uz+=x.uz;kend+=x.kend;}
   r.insert(r.end(),{gram,inverse,uz,kend});return r;
 });
 m.def("work_bytes() -> int[]", [](){
   using namespace kda_paper_gpu_v7;TORCH_CHECK(bool(cached),"warm Work first");
   const auto& w=*cached;std::vector<int64_t> r;
   auto bf=[&](const auto& v){r.push_back(v.size()*sizeof(BF));r.push_back(v.capacity()*sizeof(BF));};
   bf(w.qn);bf(w.kn);bf(w.U);bf(w.Z);bf(w.Kend);bf(w.delta);bf(w.F);bf(w.inv);
   r.push_back(w.diag.size()*sizeof(float));r.push_back(w.diag.capacity()*sizeof(float));
   bf(w.snap);r.push_back(w.prefix.size()*sizeof(float));r.push_back(w.prefix.capacity()*sizeof(float));return r;
 });
#endif
 m.def("growth() -> int", [](){return kda_paper_gpu_v7::workspace_growth.load(std::memory_order_relaxed);});
 m.def("initialized_bytes() -> int", [](){return kda_paper_gpu_v7::workspace_initialized_bytes.load(std::memory_order_relaxed);});
 m.def("forward(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor idx, Tensor cu, int chunk=64, bool reuse=True, bool profiling=False, bool force_prefill=False) -> (Tensor, Tensor(a!), Tensor?)");
 m.def("core(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor idx, Tensor cu, int chunk=64, bool reuse=True, bool force_prefill=False) -> (Tensor, Tensor(a!))");
 m.def("run_out(Tensor q, Tensor k, Tensor v, Tensor prefix, Tensor beta, Tensor(a!) states, Tensor idx, Tensor cu, Tensor(b!) output, int chunk=64, bool safe_gate=False) -> (Tensor(b!), Tensor(a!), float)");
 m.def("core_prefill_prefix(Tensor q, Tensor k, Tensor v, Tensor prefix, Tensor beta, Tensor(a!) states, Tensor idx, Tensor cu, int chunk=64, bool reuse=True, bool safe_gate=False, bool profiling=False) -> (Tensor, Tensor(a!), Tensor?)");
 m.def("dense_test(Tensor a, Tensor b) -> Tensor");
 m.def("dense_bf_test(Tensor a, Tensor b, Tensor initial, bool add=False) -> Tensor");
 m.def("could_pack() -> bool", [](){return at::native::cpublas::could_pack(at::kBFloat16);});
 m.def("primitive_vector_widths() -> int[]", [](){return std::vector<int64_t>{at::vec::Vectorized<float>::size(),at::vec::Vectorized<kda_paper_gpu_v7::BF>::size()};});
}
TORCH_LIBRARY_IMPL(kda_paper_gpu_v7,CPU,m){
 m.impl("run_out",kda_paper_gpu_v7::run_out);
 m.impl("forward",kda_paper_gpu_v7::run);m.impl("core",kda_paper_gpu_v7::core);m.impl("core_prefill_prefix",kda_paper_gpu_v7::core_prefill_prefix);m.impl("dense_test",kda_paper_gpu_v7::dense_test);m.impl("dense_bf_test",kda_paper_gpu_v7::dense_bf_test);
}
