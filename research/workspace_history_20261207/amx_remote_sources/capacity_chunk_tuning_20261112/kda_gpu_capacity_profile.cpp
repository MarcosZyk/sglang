// GPU-structured KDA CPU port. No project-tuned kernels are called.
// Defaults retain SGLang's C64/BV32/OBV64. Parameters expose C, BV, OBV,
// and generic CPUBlas N-block only. Inverse/tables/snapshots/barriers remain.
// No head-owner streaming, direct producer packing, or residual solve.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/native/CPUBlas.h>
#include <ATen/cpu/vec/vec.h>
#include <ATen/cpu/vec/functional.h>
#include <torch/library.h>
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <ctime>
#include <cmath>
#include <memory>
#include <tuple>
#include <vector>

namespace kda_gpu_capacity_profile {
using BF=at::BFloat16;
constexpr int D=128, SUB=16;
constexpr float SCALE=0.08838834764831845f;
struct FloatEnv {
 unsigned old;
 FloatEnv():old(_mm_getcsr()){_mm_setcsr(old|0x8040);}
 ~FloatEnv(){_mm_setcsr(old);}
};
struct Release {~Release(){at::native::cpublas::brgemm_release();}};
inline double stamp(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
inline double cpu_stamp(){timespec t{};clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return double(t.tv_sec)+1e-9*t.tv_nsec;}

// Functional library adaptation of ordinary dense dots, including native BF16 inputs.
// Preserve native BF16 intermediates and use stock CPU reduction primitives.
// Both are portability adaptations; GPU work units and barriers are unchanged.
// Conversion and generic library packing are distinct operations, never fused
// into KDA's normalization/decay producer. No hand-coded SIMD/VNNI transpose.
struct Dense {
 int block_n; explicit Dense(int n=64):block_n(n){}
 std::vector<BF> a,b,packed;
 void mm(int M,int N,int K,const float* A,int lda,const float* B,int ldb,float* out,int ldc,bool add=false){
  a.resize(int64_t(M)*K);
  for(int i=0;i<M;++i)for(int k=0;k<K;++k)a[int64_t(i)*K+k]=BF(A[int64_t(i)*lda+k]);
  TORCH_CHECK(at::native::cpublas::could_pack(at::kBFloat16),"CPUBlas BF16 packing unavailable");
  // oneDNN transform accepts an N block <=64 in this build. Splitting an
  // ordinary dot here is a library-interface adaptation, with no KDA layout
  // or cache policy; both conversion and stock packing stay inside the dot.
  for(int j0=0;j0<N;j0+=block_n){
   int nb=std::min(block_n,N-j0);b.resize(int64_t(K)*nb);packed.resize(int64_t(K)*nb);
   for(int k=0;k<K;++k)for(int j=0;j<nb;++j)b[int64_t(k)*nb+j]=BF(B[int64_t(k)*ldb+j0+j]);
   at::native::cpublas::pack(K,nb,nb,nb,at::kBFloat16,at::kBFloat16,b.data(),packed.data());
   at::native::cpublas::brgemm(M,nb,K,K,nb,ldc,add,a.data(),packed.data(),out+j0);
  }
 }
 // Direct BF16 inputs preserve the GPU intermediate dtype. Stock library
 // packing is still done per dot; no KDA-aware packing, state blocking or
 // producer-consumer fusion is introduced by this generic primitive.
 void mm_bf(int M,int N,int K,const BF*A,int lda,const BF*B,int ldb,float*out,int ldc,bool add=false){
  TORCH_CHECK(at::native::cpublas::could_pack(at::kBFloat16),"CPUBlas BF16 packing unavailable");
  for(int j0=0;j0<N;j0+=block_n){
   int nb=std::min(block_n,N-j0);packed.resize(int64_t(K)*nb);
   at::native::cpublas::pack(K,nb,ldb,nb,at::kBFloat16,at::kBFloat16,B+j0,packed.data());
   at::native::cpublas::brgemm(M,nb,K,lda,nb,ldc,add,A,packed.data(),out+j0);
  }
 }
 // Mixed input adapter for an existing BF16 inverse and FP32 weighted
 // operand. Only the genuinely FP32 producer is rounded before the dot.
 void mm_bf_fp(int M,int N,int K,const BF*A,int lda,const float*B,int ldb,float*out,int ldc,bool add=false){
  TORCH_CHECK(at::native::cpublas::could_pack(at::kBFloat16),"CPUBlas BF16 packing unavailable");
  for(int j0=0;j0<N;j0+=block_n){
   int nb=std::min(block_n,N-j0);b.resize(int64_t(K)*nb);packed.resize(int64_t(K)*nb);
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
struct Chunk{int seq,start,length,ordinal;};
struct Shape {
 int64_t T,H,N;std::vector<Chunk> chunks;std::vector<int> offsets;
};
Shape check(const at::Tensor&q,const at::Tensor&k,const at::Tensor&v,const at::Tensor&g,const at::Tensor&beta,
            const at::Tensor&states,const at::Tensor&idx,const at::Tensor&cu,int C){
 TORCH_CHECK(C>=16&&C<=8192&&C%16==0,"chunk is a positive multiple of16 up to8192");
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
struct Work {
 int64_t T=-1,H=-1,NT=-1;int C=-1;
 std::vector<BF> qn,kn,F,inv,U,Z,Kend,delta,snap;
 std::vector<float> prefix,diag;
 void size(const Shape&s,int chunk){
  int64_t nt=s.chunks.size();
  if(T==s.T&&H==s.H&&NT==nt&&C==chunk)return;
  T=s.T;H=s.H;NT=nt;C=chunk;
  qn.resize(T*H*D);kn.resize(T*H*D);
  int64_t rows=NT*H*C*D;
  prefix.resize(rows);U.resize(rows);Z.resize(rows);Kend.resize(rows);delta.resize(rows);
  F.resize(NT*H*C*C);inv.resize(NT*H*C*C);diag.resize(NT*H*C*SUB);snap.resize(NT*H*D*D);
 }
};
thread_local std::unique_ptr<Work> cached;
// tl.sum reductions map to generic ATen reduction primitives. This is the
// library CPU counterpart of a GPU reduction, not a hand-written state kernel.
inline float square_sum(const BF*p){
 return at::vec::map_reduce_all<BF>([](auto x){return x*x;},[](auto a,auto b){return a+b;},p,D);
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
 const at::Tensor&g,const at::Tensor&beta,const at::Tensor&states,const at::Tensor&idx,at::Tensor&out,int C,bool profiling,int BV,int OBV,int dot_n,int inverse_padding){
 const auto qp=q.data_ptr<BF>(),kp=k.data_ptr<BF>(),vp=v.data_ptr<BF>();
 const auto gp=g.data_ptr<float>(),bp=beta.data_ptr<float>();const auto ip=idx.data_ptr<int>();
 auto sp=states.data_ptr<float>();auto op=out.data_ptr<BF>();
 const int64_t H=s.H,NT=s.chunks.size();
 const int64_t qs=q.stride(0),qh=q.stride(1),ks=k.stride(0),kh=k.stride(1),vs=v.stride(0),vh=v.stride(1);
 // Exact SGLang v0.5.23 decision for packed B=1 varlen input. This is a GPU
 // policy inherited unchanged, never an AMX-dependent fusion choice.
 const bool small_grid=NT*H<=256;
 std::vector<double> times(profiling?16:0);double begin=profiling?stamp():0;double cpu_begin=profiling?cpu_stamp():0;
 auto mark=[&](int phase){if(profiling){double wall_now=stamp(),cpu_now=cpu_stamp();times[phase]=wall_now-begin;times[8+phase]=cpu_now-cpu_begin;begin=stamp();cpu_begin=cpu_stamp();}};
 // q/k are distinct l2norm_fwd calls in the GPU entry point.
 at::parallel_for(0,s.T*H,0,[&](int64_t lo,int64_t hi){
  FloatEnv f;
  for(auto job=lo;job<hi;++job){
   int64_t t=job/H,h=job%H;auto src=qp+t*qs+h*qh;float sum=1e-6f+square_sum(src);
   float scale=1.f/std::sqrt(sum);
   for(int d=0;d<D;++d)w.qn[job*D+d]=BF(float(src[d])*scale);
  }
 });mark(0);
 at::parallel_for(0,s.T*H,0,[&](int64_t lo,int64_t hi){
  FloatEnv f;
  for(auto job=lo;job<hi;++job){
   int64_t t=job/H,h=job%H;auto src=kp+t*ks+h*kh;float sum=1e-6f+square_sum(src);
   float scale=1.f/std::sqrt(sum);
   for(int d=0;d<D;++d)w.kn[job*D+d]=BF(float(src[d])*scale);
  }
 });mark(1);
 // Natural-log cumsum plus exp is the portable equivalent of the GPU's
 // log2(e)-scaled cumsum plus exp2. The intermediate is FP32 in both.
 at::parallel_for(0,NT*H,0,[&](int64_t lo,int64_t hi){
  FloatEnv f;
  for(auto job=lo;job<hi;++job){auto c=s.chunks[job/H];int h=job%H;float*p=w.prefix.data()+job*C*D;
   for(int i=0;i<C;++i)for(int d=0;d<D;++d)p[i*D+d]=i<c.length?gp[(int64_t(c.start+i)*H+h)*D+d]+(i?p[(i-1)*D+d]:0.f):0.f;
  }
 });mark(2);
 auto diagonal_row=[&](int64_t ch,int i){
  auto c=s.chunks[ch/H];int h=ch%H;auto pre=w.prefix.data()+ch*C*D;
  auto dest=w.diag.data()+ch*C*SUB+i*SUB;std::fill(dest,dest+SUB,0.f);
  auto frow=w.F.data()+ch*C*C+i*C;std::fill(frow,frow+C,BF(0.f));
  if(i>=c.length)return;
  const auto qi=w.qn.data()+(int64_t(c.start+i)*H+h)*D;
  const auto ki=w.kn.data()+(int64_t(c.start+i)*H+h)*D;
  float weighted[D],weighted_key[D],ki_beta[D],qi_float[D];const int i0=(i/SUB)*SUB;
  for(int d=0;d<D;++d){ki_beta[d]=float(ki[d])*bp[int64_t(c.start+i)*H+h];qi_float[d]=float(qi[d]);}
  for(int j=i0;j<=i;++j){
   exp_row(weighted,pre+i*D,pre+j*D);
   auto kj=w.kn.data()+(int64_t(c.start+j)*H+h)*D;
   for(int d=0;d<D;++d)weighted_key[d]=float(kj[d])*weighted[d];
   float x=dot_row(ki_beta,weighted_key),y=dot_row(qi_float,weighted_key);
   dest[j-i0]=i>j?x:0.f;frow[j]=BF(y*SCALE);
  }
 };
 // Match the non-safe-gate GPU token-parallel diagonal stage. One row/head
 // is a program; no chunk-local whole-head scheduler is introduced.
 if(!small_grid){
  at::parallel_for(0,NT*H*C,0,[&](int64_t lo,int64_t hi){
   FloatEnv f;
   for(auto job=lo;job<hi;++job)diagonal_row(job/C,job%C);
  });
 }mark(3);
 struct RecomputeScratch {
  std::vector<float> bv,bk,tmp;
  explicit RecomputeScratch(int chunk):bv(chunk*D),bk(chunk*D),tmp(chunk*D){}
 };
 auto recompute=[&](int64_t job,const float* inverse,const BF* inverse_bf,int inverse_ld,Dense&mm,RecomputeScratch&scratch){
  auto c=s.chunks[job/H];int h=job%H;auto pre=w.prefix.data()+job*C*D;
  auto&bv=scratch.bv;auto&bk=scratch.bk;auto&tmp=scratch.tmp;float eg[D],end[D];
  for(int i=0;i<C;++i){
   if(i<c.length)exp_row(eg,pre+i*D,nullptr);
   for(int d=0;d<D;++d){
    const float b=i<c.length?bp[int64_t(c.start+i)*H+h]:0.f;
    bv[i*D+d]=i<c.length?float(vp[int64_t(c.start+i)*vs+h*vh+d])*b:0.f;
    bk[i*D+d]=i<c.length?float(w.kn[(int64_t(c.start+i)*H+h)*D+d])*b*eg[d]:0.f;
   }
  }
  // GPU rounds A_inv and beta-weighted operands independently before dot.
  // Multiplying beta into the inverse is a different computation and is not
  // used in this port.
  if(inverse_bf)mm.mm_bf_fp(C,D,C,inverse_bf,C,bv.data(),D,tmp.data(),D);
  else mm.mm(C,D,C,inverse,inverse_ld,bv.data(),D,tmp.data(),D);
  for(int i=0;i<C*D;++i)w.U[job*C*D+i]=BF(tmp[i]);
  if(inverse_bf)mm.mm_bf_fp(C,D,C,inverse_bf,C,bk.data(),D,tmp.data(),D);
  else mm.mm(C,D,C,inverse,inverse_ld,bk.data(),D,tmp.data(),D);
  for(int i=0;i<C*D;++i)w.Z[job*C*D+i]=BF(tmp[i]);
  for(int i=0;i<C;++i){
   if(i<c.length)exp_row(end,pre+(c.length-1)*D,pre+i*D);
   for(int d=0;d<D;++d)w.Kend[job*C*D+i*D+d]=BF(i<c.length?float(w.kn[(int64_t(c.start+i)*H+h)*D+d])*end[d]:0.f);
  }
 };
 // GPU chunk/head inter coefficients and 16-block inverse. Full inverse
 // construction is retained; no state-dependent residual solve is imported.
 at::parallel_for(0,NT*H,0,[&](int64_t lo,int64_t hi){
  FloatEnv f;Release release;Dense mm(dot_n);RecomputeScratch scratch(C);
  const int ld=C+inverse_padding;
  std::vector<float> L(C*ld),M(C*ld);
  float ka[SUB*D],qa[SUB*D],kb[D*SUB],ak[SUB*SUB],aq[SUB*SUB],eg[D],temp[SUB*SUB],sum[SUB*SUB];
  for(auto job=lo;job<hi;++job){
   auto c=s.chunks[job/H];int h=job%H;auto pre=w.prefix.data()+job*C*D;
   std::fill(L.begin(),L.end(),0.f);std::fill(M.begin(),M.end(),0.f);
   if(small_grid)for(int i=0;i<C;++i)diagonal_row(job,i);
   for(int i=0;i<C;++i)for(int j=0;j<SUB;++j)L[i*ld+(i/SUB)*SUB+j]=w.diag[job*C*SUB+i*SUB+j];
   for(int i0=SUB;i0<c.length;i0+=SUB){
    for(int i=0;i<SUB;++i){
     if(i0+i<c.length)exp_row(eg,pre+(i0+i)*D,pre+i0*D);
     for(int d=0;d<D;++d){
      ka[i*D+d]=i0+i<c.length?float(w.kn[(int64_t(c.start+i0+i)*H+h)*D+d])*eg[d]:0.f;
      qa[i*D+d]=i0+i<c.length?float(w.qn[(int64_t(c.start+i0+i)*H+h)*D+d])*eg[d]:0.f;
     }
    }
    for(int j0=0;j0<i0;j0+=SUB){
     for(int j=0;j<SUB;++j){
      exp_row(eg,pre+i0*D,pre+(j0+j)*D);
      for(int d=0;d<D;++d)kb[d*SUB+j]=float(w.kn[(int64_t(c.start+j0+j)*H+h)*D+d])*eg[d];
     }
     mm.mm(SUB,SUB,D,ka,D,kb,SUB,ak,SUB);
     mm.mm(SUB,SUB,D,qa,D,kb,SUB,aq,SUB);
     for(int i=0;i<SUB;++i)for(int j=0;j<SUB;++j){
      const int ii=i0+i,jj=j0+j;
      L[ii*ld+jj]=ii<c.length?bp[int64_t(c.start+ii)*H+h]*ak[i*SUB+j]:0.f;
      w.F[job*C*C+ii*C+jj]=BF(ii<c.length?aq[i*SUB+j]*SCALE:0.f);
     }
    }
   }
   // Diagonal 16x16 unit-lower inverses (the GPU's forward substitution).
   for(int i0=0;i0<C;i0+=SUB)for(int i=0;i<SUB;++i){
    int ii=i0+i;M[ii*ld+ii]=1.f;
    for(int j=0;j<i;++j){int jj=i0+j;float z=0.f;
     for(int a=jj;a<ii;++a)z+=L[ii*ld+a]*M[a*ld+jj];
     M[ii*ld+jj]=-z;
    }
   }
   // Block identity: M_ij=-M_ii*sum_{a=j}^{i-1}(L_ia*M_aj).
   // These are ordinary FP32 dots, exactly the GPU merged-inverse dependency;
   // this is not our AMX residual or triangular packing redesign.
   for(int i0=SUB;i0<C;i0+=SUB)for(int j0=0;j0<i0;j0+=SUB){
    std::fill(sum,sum+SUB*SUB,0.f);
    for(int a0=j0;a0<i0;a0+=SUB)Dense::fp(SUB,SUB,SUB,L.data()+i0*ld+a0,ld,M.data()+a0*ld+j0,ld,sum,SUB,a0!=j0);
    Dense::fp(SUB,SUB,SUB,M.data()+i0*ld+i0,ld,sum,SUB,temp,SUB);
    for(int i=0;i<SUB;++i)for(int j=0;j<SUB;++j)M[(i0+i)*ld+j0+j]=-temp[i*SUB+j];
   }
   if(small_grid)recompute(job,M.data(),nullptr,ld,mm,scratch);
   else for(int i=0;i<C;++i)for(int j=0;j<C;++j)w.inv[job*C*C+i*C+j]=BF(M[i*ld+j]);
  }
 });mark(4);
 // Large-grid GPU path materializes BF16 Akk, then launches recompute.
 if(!small_grid){
  at::parallel_for(0,NT*H,0,[&](int64_t lo,int64_t hi){
   FloatEnv f;Release release;Dense mm(dot_n);RecomputeScratch scratch(C);
   for(auto job=lo;job<hi;++job)recompute(job,nullptr,w.inv.data()+job*C*C,C,mm,scratch);
  });
 }mark(5);
 // GPU state grid: (value tile, sequence*head), each program traverses chunks.
 at::parallel_for(0,s.N*H*(D/BV),0,[&](int64_t lo,int64_t hi){
  FloatEnv f;Release release;Dense mm(dot_n);
  std::vector<float> live(BV*D),pred(C*BV);
  std::vector<BF> st(D*BV),dt(BV*C);
  for(auto job=lo;job<hi;++job){
   int iv=job%(D/BV);int64_t nh=job/(D/BV);int n=nh/H,h=nh%H;if(ip[n]<0)continue;
   float*state=sp+(int64_t(ip[n])*H+h)*D*D+iv*BV*D;
   std::copy(state,state+BV*D,live.begin());
   for(int ci=s.offsets[n];ci<s.offsets[n+1];++ci){
    int64_t ch=int64_t(ci)*H+h;auto c=s.chunks[ci];auto pre=w.prefix.data()+ch*C*D;
    for(int i=0;i<BV*D;++i)w.snap[ch*D*D+iv*BV*D+i]=BF(live[i]);
    for(int k=0;k<D;++k)for(int v=0;v<BV;++v)st[k*BV+v]=BF(live[v*D+k]);
    mm.mm_bf(C,BV,D,w.Z.data()+ch*C*D,D,st.data(),BV,pred.data(),BV);
    for(int i=0;i<C;++i)for(int v=0;v<BV;++v){
     float delta=i<c.length?float(w.U[ch*C*D+i*D+iv*BV+v])-pred[i*BV+v]:0;
     auto bdelta=BF(delta);w.delta[ch*C*D+i*D+iv*BV+v]=bdelta;dt[v*C+i]=bdelta;
    }
    float decay[D];exp_row(decay,pre+(c.length-1)*D,nullptr);
    for(int v=0;v<BV;++v)for(int k=0;k<D;++k)live[v*D+k]*=decay[k];
    mm.mm_bf(BV,D,C,dt.data(),C,w.Kend.data()+ch*C*D,D,live.data(),D,true);
   }
   std::copy(live.begin(),live.end(),state);
  }
 });
 mark(6);
 // GPU independent output grid: (value tile, chunk, head).
 at::parallel_for(0,NT*H*(D/OBV),0,[&](int64_t lo,int64_t hi){
  FloatEnv f;Release release;Dense mm(dot_n);
  std::vector<BF> qg(C*D),st(D*OBV);
  std::vector<float> result(C*OBV);float eg[D];
  for(auto job=lo;job<hi;++job){
   int iv=job%(D/OBV);int64_t ch=job/(D/OBV);auto c=s.chunks[ch/H];int h=ch%H;
   if(ip[c.seq]<0)continue;auto pre=w.prefix.data()+ch*C*D;
   for(int i=0;i<C;++i){
    if(i<c.length)exp_row(eg,pre+i*D,nullptr);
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
 const at::Tensor&beta,const at::Tensor&states,const at::Tensor&idx,const at::Tensor&cu,at::Tensor&out,int BV){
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
 const at::Tensor&states,const at::Tensor&idx,const at::Tensor&cu,int64_t chunk,bool reuse,bool profiling,bool force_prefill,int64_t state_tile,int64_t output_tile,int64_t dot_n,int64_t inverse_padding){
 TORCH_CHECK((state_tile==16||state_tile==32||state_tile==64||state_tile==128)&&(output_tile==32||output_tile==64||output_tile==128)&&(dot_n==16||dot_n==32||dot_n==64),"valid parameter-only tile sizes");
 TORCH_CHECK(inverse_padding==0||inverse_padding==16,"inverse padding0/16");
 auto s=check(q,k,v,g,beta,states,idx,cu,chunk);auto output=at::zeros(q.sizes(),q.options());
 bool short_call=!force_prefill;auto cp=cu.data_ptr<int>();for(int n=0;n<s.N;++n)short_call=short_call&&(cp[n+1]-cp[n]<=1);
 std::vector<double> times(profiling?8:0);
 if(short_call){double begin=profiling?stamp():0;decode(s,q,k,v,g,beta,states,idx,cu,output,state_tile);if(profiling)times[6]=stamp()-begin;}
 else{
  std::unique_ptr<Work> fresh;
  if(reuse){if(!cached)cached=std::make_unique<Work>();}else fresh=std::make_unique<Work>();
  Work&w=reuse?*cached:*fresh;w.size(s,chunk);times=prefill(s,w,q,k,v,g,beta,states,idx,output,chunk,profiling,state_tile,output_tile,dot_n,inverse_padding);
 }
 c10::optional<at::Tensor> stats;
 if(profiling)stats=at::tensor(times,at::TensorOptions().dtype(at::kDouble));
 return {output,states,stats};
}
std::tuple<at::Tensor,at::Tensor> core(const at::Tensor&q,const at::Tensor&k,const at::Tensor&v,const at::Tensor&g,const at::Tensor&beta,
 const at::Tensor&states,const at::Tensor&idx,const at::Tensor&cu,int64_t chunk,bool reuse,bool force_prefill,int64_t state_tile,int64_t output_tile,int64_t dot_n,int64_t inverse_padding){
 auto result=run(q,k,v,g,beta,states,idx,cu,chunk,reuse,false,force_prefill,state_tile,output_tile,dot_n,inverse_padding);
 return {std::get<0>(result),std::get<1>(result)};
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
TORCH_LIBRARY(kda_gpu_capacity_profile,m){
 m.def("forward(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor idx, Tensor cu, int chunk=64, bool reuse=True, bool profiling=False, bool force_prefill=False, int state_tile=32, int output_tile=64, int dot_n=64, int inverse_padding=0) -> (Tensor, Tensor(a!), Tensor?)");
 m.def("core(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor idx, Tensor cu, int chunk=64, bool reuse=True, bool force_prefill=False, int state_tile=32, int output_tile=64, int dot_n=64, int inverse_padding=0) -> (Tensor, Tensor(a!))");
 m.def("dense_test(Tensor a, Tensor b) -> Tensor");
 m.def("dense_bf_test(Tensor a, Tensor b, Tensor initial, bool add=False) -> Tensor");
 m.def("could_pack() -> bool", [](){return at::native::cpublas::could_pack(at::kBFloat16);});
 m.def("primitive_vector_widths() -> int[]", [](){return std::vector<int64_t>{at::vec::Vectorized<float>::size(),at::vec::Vectorized<kda_gpu_capacity_profile::BF>::size()};});
}
TORCH_LIBRARY_IMPL(kda_gpu_capacity_profile,CPU,m){
 m.impl("forward",kda_gpu_capacity_profile::run);m.impl("core",kda_gpu_capacity_profile::core);m.impl("dense_test",kda_gpu_capacity_profile::dense_test);m.impl("dense_bf_test",kda_gpu_capacity_profile::dense_bf_test);
}
