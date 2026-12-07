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

#include <chrono>
#include <ctime>
#include <sys/resource.h>
#include <memory>
#include <sched.h>
using DiagnosticResult=std::tuple<at::Tensor,at::Tensor,at::Tensor>;
inline double diagnostic_ns(){return double(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());}
inline double diagnostic_thread_ns(){struct timespec ts;clock_gettime(CLOCK_THREAD_CPUTIME_ID,&ts);return double(ts.tv_sec)*1e9+ts.tv_nsec;}
struct ClockPhases {
 bool on;double *row,last,last_cpu;int phase;
 ClockPhases(bool enabled,double* r):on(enabled),row(r),last(enabled?diagnostic_ns():0),last_cpu(enabled?diagnostic_thread_ns():0),phase(2){}
 void next(int p){if(on){double now=diagnostic_ns(),cpu=diagnostic_thread_ns();row[phase]+=now-last;row[16+phase]+=cpu-last_cpu;last=now;last_cpu=cpu;}phase=p;}
};

namespace clean_workspace {
using BF=at::BFloat16;
constexpr int D=128;
// Scope denormal handling to this worker invocation, restoring caller MXCSR.
// Terms smaller than FP32 normal range contribute far below the accuracy gate.
struct ScopedFTZ { unsigned previous; ScopedFTZ():previous(_mm_getcsr()){_mm_setcsr(previous|0x8040);} ~ScopedFTZ(){_mm_setcsr(previous);} };
struct Scratch {
 std::vector<float> s,q,k,e,r,coeff,a,inter,delta,kend,pfx;
 std::vector<BF> rb,bp,ab,db,kb;
 Scratch(int C,bool lean=false):s(lean?0:D*D),q(lean?D:C*D),k(lean?D:C*D),e(lean?D:C*D),r(lean?0:2*C*D),coeff(lean?0:C*C),a(lean?0:C*C),inter(lean?0:2*C*D),delta(lean?0:C*D),kend(lean?0:D*C),pfx(lean?0:C*D),rb(lean?0:2*C*D),bp(lean?0:D*D),ab(lean?0:C*C),db(lean?0:C*D),kb(lean?0:D*C){}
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

namespace diagnosis_core {
using Result=std::tuple<at::Tensor,at::Tensor>;
DiagnosticResult run(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,const at::Tensor& g,const at::Tensor& beta,const at::Tensor& states,const at::Tensor& indices,const at::Tensor& cu,int64_t chunk,int64_t mode,int64_t tune,int64_t workspace,int64_t grain,int64_t parts,bool profile){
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
 TORCH_CHECK(tune>=0 && tune<=7,"tune0..7");
 TORCH_CHECK(workspace>=0 && workspace<=3 && grain>=0,"workspace0full/1lean/2cached-full/3cached-lean, grain>=0");TORCH_CHECK(parts==1 || parts==2 || parts==3 || parts==4 || parts==8,"parts1/2/3/4/8");if(parts>1){TORCH_CHECK(mode==7 || mode==2,"value partition only on recurrent path");for(int n=0;n<N;++n)TORCH_CHECK(cp[n+1]-cp[n]<=16,"value partition only for short sequences");}
 auto stats=profile?at::zeros({N*H*parts+1,32},q.options().dtype(at::kDouble)):at::empty({0,32},q.options().dtype(at::kDouble));auto dp=stats.data_ptr<double>();
 double begin=profile?diagnostic_ns():0;double begin_cpu=profile?diagnostic_thread_ns():0;struct rusage ru_caller0;if(profile)getrusage(RUSAGE_THREAD,&ru_caller0);
 auto output=at::zeros({T,H,D},q.options());auto final=states;
 auto qp=q.data_ptr<BF>(),kp=k.data_ptr<BF>(),vp=v.data_ptr<BF>(),op=output.data_ptr<BF>();auto gp=g.data_ptr<float>(),bet=beta.data_ptr<float>(),sp=final.data_ptr<float>();
 int64_t qs=q.stride(0),qh=q.stride(1),ks=k.stride(0),kh=k.stride(1),vs=v.stride(0),vh=v.stride(1);
 if(profile)dp[1]=diagnostic_ns()-begin;
 double parallel_start=profile?diagnostic_ns():0;
 at::parallel_for(0,N*H*parts,grain,[&](int64_t lo,int64_t hi){
  double *dr=profile?dp+(lo+1)*32:nullptr;double entry=profile?diagnostic_ns():0;double entry_cpu=profile?diagnostic_thread_ns():0;struct rusage ru0;if(profile)getrusage(RUSAGE_THREAD,&ru0);
  if(profile){dr[12]=lo;dr[13]=hi;dr[14]=sched_getcpu();dr[15]=1;}
  ClockPhases ph(profile,dr);
  ScopedFTZ denormal_scope;
  bool lean=(workspace==1 || workspace==3) && (mode==7 || mode==2);
  if(lean)for(int64_t task=lo;task<hi;++task){int n=task/(H*parts);if(cp[n+1]-cp[n]>16){lean=false;break;}}
  std::unique_ptr<Scratch> owned;thread_local std::unique_ptr<Scratch> cached_full,cached_short;
  Scratch* work=nullptr;
  if(workspace<2){owned=std::make_unique<Scratch>(chunk,lean);work=owned.get();}
  else{auto& cache=lean?cached_short:cached_full;if(!cache || (!lean && cache->q.size()!=chunk*D))cache=std::make_unique<Scratch>(chunk,lean);work=cache.get();}
  Scratch& z=*work;ph.next(3);
  for(int64_t task=lo;task<hi;++task){
   int n=task/(H*parts),h=(task/parts)%H,value_begin=(task%parts)*D/parts,value_end=((task%parts)+1)*D/parts;if(ip[n]<0)continue;int selected=(mode==7 ? (cp[n+1]-cp[n]<=16?2:8):mode);float* state=sp+(int64_t(ip[n])*H+h)*D*D;
   if(selected==2){ph.next(8);
    for(int t=cp[n];t<cp[n+1];++t){
     norm_row(z.q.data(),z.k.data(),z.e.data(),qp+t*qs+h*qh,kp+t*ks+h*kh,gp+(int64_t(t)*H+h)*D);
     for(int value=value_begin;value<value_end;++value){
      __m512 live[8];__m512 sum=_mm512_setzero_ps();
      for(int b=0;b<8;++b){live[b]=_mm512_mul_ps(_mm512_loadu_ps(state+value*D+b*16),_mm512_loadu_ps(z.e.data()+b*16));sum=_mm512_fmadd_ps(live[b],_mm512_loadu_ps(z.k.data()+b*16),sum);}
      float delta=(float(vp[t*vs+h*vh+value])-_mm512_reduce_add_ps(sum))*bet[t*H+h];sum=_mm512_setzero_ps();
      for(int b=0;b<8;++b){live[b]=_mm512_fmadd_ps(_mm512_loadu_ps(z.k.data()+b*16),_mm512_set1_ps(delta),live[b]);_mm512_storeu_ps(state+value*D+b*16,live[b]);sum=_mm512_fmadd_ps(live[b],_mm512_loadu_ps(z.q.data()+b*16),sum);}
      op[(int64_t(t)*H+h)*D+value]=BF(_mm512_reduce_add_ps(sum));
     }
    }
    ph.next(3);continue;
   }
   if(selected!=8)for(int key=0;key<D;++key)for(int value=0;value<D;++value)z.s[key*D+value]=state[value*D+key];
   if(selected==6){
    for(int t=cp[n];t<cp[n+1];++t){
     norm_row(z.q.data(),z.k.data(),z.e.data(),qp+t*qs+h*qh,kp+t*ks+h*kh,gp+(int64_t(t)*H+h)*D);
     for(int d=0;d<D;++d)z.delta[d]=float(vp[t*vs+h*vh+d]);
     k3_kda_step(z.s.data(),z.inter.data(),z.q.data(),z.k.data(),z.delta.data(),z.e.data(),bet[t*H+h],D,D);
     for(int d=0;d<D;++d)op[(int64_t(t)*H+h)*D+d]=BF(z.inter[d]);
    }
    for(int v=0;v<D;++v)for(int d=0;d<D;++d)state[v*D+d]=z.s[d*D+v];
    continue;
   }
   if(selected==3){
    for(int t=cp[n];t<cp[n+1];++t){
     norm_row(z.q.data(),z.k.data(),z.e.data(),qp+t*qs+h*qh,kp+t*ks+h*kh,gp+(int64_t(t)*H+h)*D);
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
     ph.next(3);int m=std::min(C,cp[n+1]-start);std::fill(z.delta.begin(),z.delta.end(),0.f);std::fill(z.coeff.begin(),z.coeff.end(),0.f);std::fill(z.a.begin(),z.a.end(),0.f);std::fill(z.kend.begin(),z.kend.end(),0.f);
     for(int i=0;i<m;++i){
      norm_row(z.q.data()+i*D,z.k.data()+i*D,z.e.data()+i*D,qp+(start+i)*qs+h*qh,kp+(start+i)*ks+h*kh,gp+(int64_t(start+i)*H+h)*D);
      if(dense)for(int d=0;d<D;++d)z.pfx[i*D+d]=gp[(int64_t(start+i)*H+h)*D+d]+(i?z.pfx[(i-1)*D+d]:0.f);
     }
     ph.next(4);
     // Incoming-state rows use inclusive channelwise decay. No positive exponents.
     alignas(64) float cumulative[D];std::fill(cumulative,cumulative+D,1.f);
     for(int i=0;i<m;++i){
      if(dense)for(int d=0;d<D;d+=16)at::vec::Vectorized<float>::loadu(z.pfx.data()+i*D+d).exp().store(cumulative+d);
      for(int d=0;d<D;++d){if(!dense)cumulative[d]*=z.e[i*D+d];z.r[i*D+d]=z.k[i*D+d]*cumulative[d];z.r[(m+i)*D+d]=z.q[i*D+d]*cumulative[d];}
     }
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
      for(int i=0;i<2*m;++i)for(int d=0;d<D;d+=16)_mm256_storeu_si256((__m256i*)(z.rb.data()+i*D+d),(__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(z.r.data()+i*D+d)));
      at::native::cpublas::brgemm(2*m,D,D,D,D,D,false,z.rb.data(),z.bp.data(),z.inter.data());
     }else mm(2*m,D,D,z.r.data(),D,z.s.data(),D,z.inter.data(),D,false,amx,z.rb.data(),z.bp.data());
     ph.next(5);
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
     ph.next(6);
     // L delta = beta*(v - incoming prediction), unit-lower-triangular L.
     for(int i=0;i<m;++i){
      for(int d=0;d<D;++d)z.delta[i*D+d]=bet[(start+i)*H+h]*(float(vp[(start+i)*vs+h*vh+d])-z.inter[i*D+d]);
      for(int j=0;j<i;++j)for(int d=0;d<D;d+=16){auto delta=_mm512_fnmadd_ps(_mm512_set1_ps(z.a[i*C+j]),_mm512_loadu_ps(z.delta.data()+j*D+d),_mm512_loadu_ps(z.delta.data()+i*D+d));_mm512_storeu_ps(z.delta.data()+i*D+d,delta);}
     }
     mm(m,D,C,z.coeff.data(),C,z.delta.data(),D,z.inter.data()+m*D,D,true,amx,z.ab.data(),z.bp.data());
     for(int i=0;i<m;++i)for(int d=0;d<D;++d)op[(int64_t(start+i)*H+h)*D+d]=BF(z.inter[(m+i)*D+d]);
     ph.next(7);
     if(canonical){
      // Fused reverse decay scan and BF16/VNNI construction, no K_weighted FP32 matrix.
      std::fill(z.bp.begin(),z.bp.end(),BF(0));std::fill(z.kb.begin(),z.kb.end(),BF(0));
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
      for(int value=0;value<D;++value)for(int d=0;d<D;d+=16)_mm512_storeu_ps(state+value*D+d,_mm512_mul_ps(_mm512_loadu_ps(state+value*D+d),_mm512_load_ps(tail+d)));
      at::native::cpublas::brgemm(D,D,C,C,D,D,true,z.kb.data(),z.bp.data(),state);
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
    ph.next(9);at::native::cpublas::brgemm_release();ph.next(3);
   }
   if(selected!=8)for(int value=0;value<D;++value)for(int key=0;key<D;++key)state[value*D+key]=z.s[key*D+value];
  }
  ph.next(10);if(profile){struct rusage ru1;getrusage(RUSAGE_THREAD,&ru1);dr[0]=diagnostic_ns()-entry;dr[16]=diagnostic_thread_ns()-entry_cpu;dr[26]=ru1.ru_nvcsw-ru0.ru_nvcsw;dr[27]=ru1.ru_nivcsw-ru0.ru_nivcsw;dr[28]=sched_getcpu();dr[29]=entry-begin;dr[30]=diagnostic_ns()-begin;}
 });
 if(profile){dp[0]=diagnostic_ns()-begin;dp[2]=diagnostic_ns()-parallel_start;dp[16]=diagnostic_thread_ns()-begin_cpu;struct rusage ru_caller1;getrusage(RUSAGE_THREAD,&ru_caller1);dp[26]=ru_caller1.ru_nvcsw-ru_caller0.ru_nvcsw;dp[27]=ru_caller1.ru_nivcsw-ru_caller0.ru_nivcsw;}
 return {output,final,stats};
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

}
namespace clean_workspace {
at::Tensor overhead(int64_t tasks,int64_t grain,int64_t scratch,bool profile){
 TORCH_CHECK(tasks>=1&&tasks<=1024&&grain>=0&&scratch>=0&&scratch<=3,"overhead controls");
 auto stats=at::zeros({tasks+1,16},at::TensorOptions().dtype(at::kDouble));double* dp=stats.data_ptr<double>();double begin=profile?diagnostic_ns():0;
 at::parallel_for(0,tasks,grain,[&](int64_t lo,int64_t hi){double start=profile?diagnostic_ns():0;double* row=dp+(lo+1)*16;
  double allocated=0;
  {std::unique_ptr<Scratch> z;std::vector<float> lean;thread_local std::unique_ptr<Scratch> cached;
   if(scratch==1)z=std::make_unique<Scratch>(32);
   if(scratch==2)lean.resize(3*D);
   if(scratch==3&&!cached)cached=std::make_unique<Scratch>(32);
   if(profile)allocated=diagnostic_ns();
   volatile float sum=0;for(int j=lo;j<hi;++j)sum=sum+float(j);
   if(z)sum=sum+z->s[0];if(!lean.empty())sum=sum+lean[0];if(scratch==3)sum=sum+cached->s[0];
  }
  if(profile){row[0]=diagnostic_ns()-start;row[2]=allocated-start;row[12]=lo;row[13]=hi;row[14]=sched_getcpu();row[15]=1;}
 });if(profile)dp[0]=diagnostic_ns()-begin;return stats;
}
TORCH_LIBRARY(clean_workspace,m){
 m.def("forward(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor idx, Tensor cu, int chunk, int mode, int tune, int workspace, int grain, int parts, bool profile) -> (Tensor, Tensor(a!), Tensor)");
 m.def("overhead(int tasks, int grain, int scratch, bool profile) -> Tensor",overhead);
}
TORCH_LIBRARY_IMPL(clean_workspace,CPU,m){m.impl("forward",diagnosis_core::run);}
}
