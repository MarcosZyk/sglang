// Opt-in A3B CPU decode: clean GPU-shaped 3-stage baseline and CPU designs.
// All worker scratch is fixed stack storage. Caller owns reusable outputs.
#include <ATen/ATen.h>
#include <ATen/cpu/vec/vec.h>
#include <torch/library.h>
#include <omp.h>
#include <immintrin.h>
#include <array>
#include <chrono>
#include <cmath>
#include <vector>
namespace kda_decode_l1_diag {
using BF=at::BFloat16;
using V=at::vec::Vectorized<float>;
constexpr int D=128;
using Time=std::chrono::steady_clock;
double ms(){return std::chrono::duration<double,std::milli>(Time::now().time_since_epoch()).count();}
inline __m512 loadbf(const BF* p){
 return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)),16));
}
inline void storebf(BF* p,__m512 x){_mm256_storeu_si256((__m256i*)p,(__m256i)_mm512_cvtneps_pbh(x));}
inline __m512 roundbf(__m512 x){
 auto b=(__m256i)_mm512_cvtneps_pbh(x);
 return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b),16));
}
inline __m512 expv(__m512 x){return V(x).exp();}
inline __m512 sigmoid(__m512 x){return _mm512_div_ps(_mm512_set1_ps(1),_mm512_add_ps(_mm512_set1_ps(1),expv(_mm512_sub_ps(_mm512_setzero_ps(),x))));}
struct FTZ {unsigned old;FTZ():old(_mm_getcsr()){_mm_setcsr(old|0x8040);}~FTZ(){_mm_setcsr(old);}};
struct alignas(64) Operands {float q[D],k[D],a[D],v[D];float beta,kq;};
struct View {
 const BF *x,*g,*b,*ng;
 const float *w,*cb,*factor,*bias,*nw,*nb;
 BF *csb,*qkv,*co,*out;
 float *csf,*state;
 int64_t H,B,C,xs,gs,bs,ns,c0,c1,c2;
 const int64_t* idx;
 float lower,eps; bool preserve,algebra;
};
// pack() returns owned FP32 constants; caller caches by identity AND tensor version.
std::vector<at::Tensor> pack(const at::Tensor& cw,const c10::optional<at::Tensor>& cb,
 const at::Tensor& al,const at::Tensor& dt,const c10::optional<at::Tensor>& nw,
 const c10::optional<at::Tensor>& nb) {
 TORCH_CHECK(cw.device().is_cpu() && cw.dim()==2 && cw.size(1)==4,"conv weight [3HD,4]");
 auto opt=cw.options().dtype(at::kFloat);
 auto cv=[](const c10::optional<at::Tensor>& t,at::TensorOptions o){
  return t.has_value() && t->defined()?t->to(at::kFloat).contiguous().clone():at::empty({0},o);
 };
 return {cw.to(at::kFloat).transpose(0,1).contiguous().clone(),cv(cb,opt),
  al.to(at::kFloat).contiguous().exp(),dt.to(at::kFloat).contiguous().clone(),cv(nw,opt),cv(nb,opt)};
}
inline void conv_head(const View& a,int n,int h,float* local) {
 int64_t slot=a.idx[n]; const BF* x=a.x+n*a.xs;
 const __m512i offsets=_mm512_mullo_epi32(_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15),_mm512_set1_epi32(a.c1));
 for(int part=0;part<3;++part)for(int d=0;d<D;d+=16){
  int64_t c=part*a.H*D+h*D+d,base=slot*a.c0+c*a.c1;
  __m512 old[3];
  if(a.csf)for(int j=0;j<3;++j)old[j]=a.c1==1?_mm512_loadu_ps(a.csf+base+j*a.c2):_mm512_i32gather_ps(offsets,a.csf+base+j*a.c2,4);
  else if(a.c1==1)for(int j=0;j<3;++j)old[j]=loadbf(a.csb+base+j*a.c2);
  else {
   alignas(64) float tmp[3][16];
   for(int j=0;j<3;++j)for(int k=0;k<16;++k)tmp[j][k]=float(a.csb[base+k*a.c1+j*a.c2]);
   for(int j=0;j<3;++j)old[j]=_mm512_load_ps(tmp[j]);
  }
  auto cur=loadbf(x+c),sum=_mm512_setzero_ps();
  // Separate mul/add matches the old conv and avoids introducing FMA rounding.
  for(int j=0;j<3;++j)sum=_mm512_add_ps(sum,_mm512_mul_ps(old[j],_mm512_loadu_ps(a.w+j*a.C+c)));
  sum=_mm512_add_ps(sum,_mm512_mul_ps(cur,_mm512_loadu_ps(a.w+3*a.C+c)));
  if(a.cb)sum=_mm512_add_ps(sum,_mm512_loadu_ps(a.cb+c));
  auto silu=_mm512_mul_ps(sum,sigmoid(sum));
  // Conv BF16 boundary is always retained.
  auto quant=roundbf(silu);
  if(local)_mm512_store_ps(local+part*D+d,quant);
  else storebf(a.qkv+n*a.C+c,quant);
  if(a.csf){
   if(a.c1==1){
    _mm512_storeu_ps(a.csf+base,old[1]);_mm512_storeu_ps(a.csf+base+a.c2,old[2]);_mm512_storeu_ps(a.csf+base+2*a.c2,cur);
   }else{
    _mm512_i32scatter_ps(a.csf+base,offsets,old[1],4);
    _mm512_i32scatter_ps(a.csf+base+a.c2,offsets,old[2],4);
    _mm512_i32scatter_ps(a.csf+base+2*a.c2,offsets,cur,4);
   }
  } else if(a.c1==1){
   storebf(a.csb+base,old[1]);storebf(a.csb+base+a.c2,old[2]);storebf(a.csb+base+2*a.c2,cur);
  } else {
   for(int k=0;k<16;++k){
    a.csb[base+k*a.c1]=a.csb[base+k*a.c1+a.c2];
    a.csb[base+k*a.c1+a.c2]=a.csb[base+k*a.c1+2*a.c2];
    a.csb[base+k*a.c1+2*a.c2]=x[c+k];
   }
  }
 }
}
inline void operands(const View& a,int n,int h,const float* local,Operands& z){
 __m512 qs=_mm512_setzero_ps(),ks=qs;
 for(int d=0;d<D;d+=16){
  auto q=local?_mm512_load_ps(local+d):loadbf(a.qkv+n*a.C+h*D+d);
  auto k=local?_mm512_load_ps(local+D+d):loadbf(a.qkv+n*a.C+a.H*D+h*D+d);
  auto v=local?_mm512_load_ps(local+2*D+d):loadbf(a.qkv+n*a.C+2*a.H*D+h*D+d);
  _mm512_store_ps(z.q+d,q);_mm512_store_ps(z.k+d,k);_mm512_store_ps(z.v+d,v);
  qs=_mm512_add_ps(qs,_mm512_mul_ps(q,q));ks=_mm512_add_ps(ks,_mm512_mul_ps(k,k));
 }
 float qscale=(1.f/std::sqrt(_mm512_reduce_add_ps(qs)+1e-6f))*(1.f/std::sqrt(float(D)));
 float kscale=1.f/std::sqrt(_mm512_reduce_add_ps(ks)+1e-6f);
 __m512 dot=_mm512_setzero_ps();
 for(int d=0;d<D;d+=16){
  auto q=_mm512_mul_ps(_mm512_load_ps(z.q+d),_mm512_set1_ps(qscale));
  auto k=_mm512_mul_ps(_mm512_load_ps(z.k+d),_mm512_set1_ps(kscale));
  _mm512_store_ps(z.q+d,q);_mm512_store_ps(z.k+d,k);
  if(a.algebra)dot=_mm512_fmadd_ps(q,k,dot);
  auto x=_mm512_add_ps(loadbf(a.g+n*a.gs+h*D+d),_mm512_loadu_ps(a.bias+h*D+d));
  __m512 gate;
  if(std::isnan(a.lower)){
   auto small=V(expv(_mm512_min_ps(x,_mm512_set1_ps(20.f)))).log1p();
   auto sp=_mm512_mask_blend_ps(_mm512_cmp_ps_mask(x,_mm512_set1_ps(20.f),_CMP_GT_OQ),small,x);
   gate=_mm512_mul_ps(_mm512_set1_ps(-a.factor[h]),sp);
  } else gate=_mm512_mul_ps(_mm512_set1_ps(a.lower),sigmoid(_mm512_mul_ps(x,_mm512_set1_ps(a.factor[h]))));
  _mm512_store_ps(z.a+d,expv(gate));
 }
 z.kq=a.algebra?_mm512_reduce_add_ps(dot):0.f;
 float raw=float(a.b[n*a.bs+h]);z.beta=1.f/(1.f+std::exp(-raw));
}
inline void tile32(float* state,const Operands& z,int start,float* out){
 alignas(64) float tile[32][D],delta[32];
 // Preserve GPU 2D tile-first ordering. Scratch is 16KiB, never allocated.
 for(int r=0;r<32;++r)for(int b=0;b<8;++b)
  _mm512_store_ps(tile[r]+16*b,_mm512_mul_ps(_mm512_loadu_ps(state+(start+r)*D+16*b),_mm512_load_ps(z.a+16*b)));
 for(int r=0;r<32;++r){
  __m512 pred=_mm512_setzero_ps();
  for(int b=0;b<8;++b)pred=_mm512_fmadd_ps(_mm512_load_ps(tile[r]+16*b),_mm512_load_ps(z.k+16*b),pred);
  delta[r]=(z.v[start+r]-_mm512_reduce_add_ps(pred))*z.beta;
 }
 for(int r=0;r<32;++r)for(int b=0;b<8;++b)
  _mm512_store_ps(tile[r]+16*b,_mm512_fmadd_ps(_mm512_set1_ps(delta[r]),_mm512_load_ps(z.k+16*b),_mm512_load_ps(tile[r]+16*b)));
 for(int r=0;r<32;++r){
  __m512 sum=_mm512_setzero_ps();
  for(int b=0;b<8;++b){
   auto live=_mm512_load_ps(tile[r]+16*b);
   _mm512_storeu_ps(state+(start+r)*D+16*b,live);
   sum=_mm512_fmadd_ps(live,_mm512_load_ps(z.q+16*b),sum);
  }
  out[start+r]=_mm512_reduce_add_ps(sum);
 }
}
template<int STYLE,int U> inline void rows(float* state,const Operands& z,int start,int count,float* out){
 for(int r=start;r<start+count;r+=U){
  __m512 live[U][8],pred[U],old[U];
  for(int u=0;u<U;++u){pred[u]=_mm512_setzero_ps();old[u]=_mm512_setzero_ps();}
  _mm_prefetch((char*)(state+(r+U)*D),_MM_HINT_T0);
  for(int b=0;b<8;++b)for(int u=0;u<U;++u){
   live[u][b]=_mm512_mul_ps(_mm512_loadu_ps(state+(r+u)*D+b*16),_mm512_load_ps(z.a+b*16));
   pred[u]=_mm512_fmadd_ps(live[u][b],_mm512_load_ps(z.k+b*16),pred[u]);
   if constexpr(STYLE==2)old[u]=_mm512_fmadd_ps(live[u][b],_mm512_load_ps(z.q+b*16),old[u]);
  }
  float delta[U],oval[U];
  for(int u=0;u<U;++u){
   delta[u]=(z.v[r+u]-_mm512_reduce_add_ps(pred[u]))*z.beta;
   if constexpr(STYLE==2)oval[u]=_mm512_reduce_add_ps(old[u])+delta[u]*z.kq;
   old[u]=_mm512_setzero_ps();
  }
  for(int b=0;b<8;++b)for(int u=0;u<U;++u){
   live[u][b]=_mm512_fmadd_ps(_mm512_set1_ps(delta[u]),_mm512_load_ps(z.k+b*16),live[u][b]);
   _mm512_storeu_ps(state+(r+u)*D+b*16,live[u][b]);
   if constexpr(STYLE==0)old[u]=_mm512_fmadd_ps(live[u][b],_mm512_load_ps(z.q+b*16),old[u]);
  }
  for(int u=0;u<U;++u)out[r+u]=STYLE==0?_mm512_reduce_add_ps(old[u]):oval[u];
 }
}
inline void recur(float* s,const Operands& z,int start,int count,float* out,int style,int unroll){
 if(style==0){if(unroll==1)rows<0,1>(s,z,start,count,out);else rows<0,2>(s,z,start,count,out);}
 else {if(unroll==1)rows<2,1>(s,z,start,count,out);else rows<2,2>(s,z,start,count,out);}
}
inline void norm(const View& a,int n,int h,float* x){
 __m512 sum=_mm512_setzero_ps();
 for(int d=0;d<D;d+=16){
  auto v=_mm512_load_ps(x+d);if(a.preserve)v=roundbf(v);
  _mm512_store_ps(x+d,v);sum=_mm512_add_ps(sum,_mm512_mul_ps(v,v));
 }
 auto inv=_mm512_set1_ps(1.f/std::sqrt(_mm512_reduce_add_ps(sum)/D+a.eps));
 for(int d=0;d<D;d+=16){
  auto v=_mm512_mul_ps(_mm512_load_ps(x+d),inv);
  if(a.nw)v=_mm512_mul_ps(v,_mm512_loadu_ps(a.nw+d));
  if(a.nb)v=_mm512_add_ps(v,_mm512_loadu_ps(a.nb+d));
  v=_mm512_mul_ps(v,sigmoid(loadbf(a.ng+n*a.ns+h*D+d)));
  storebf(a.out+(n*a.H+h)*D+d,v);
 }
}
// mode 0=clean baseline, 1=3-stage D2 with SAME BV32 grid, 2=whole-head.
// mode 3=B1 RV64 team with explicitly synchronized full-head norm.
std::tuple<at::Tensor,c10::optional<at::Tensor>> forward(const at::Tensor& x,const at::Tensor& g,const at::Tensor& b,
 const at::Tensor& ng,const std::vector<at::Tensor>& packed,const at::Tensor& cs,
 const at::Tensor& state,const at::Tensor& idx,const at::Tensor& qkv,const at::Tensor& core,
 const at::Tensor& output,double lower,double eps,int64_t mode,int64_t style,int64_t unroll,
 bool preserve,bool profile){
 TORCH_CHECK(x.device().is_cpu() && x.scalar_type()==at::kBFloat16 && x.dim()==2 && x.stride(1)==1,"BF16 x [B,3HD]");
 int64_t B=x.size(0),H=state.size(1),C=3*H*D;
 TORCH_CHECK(B>0 && B<=16 && H==32 && x.size(1)==C,"A3B B1..16 H32 D128 only");
 for(const auto& t:{g,b,ng,state,idx,qkv,core,output})TORCH_CHECK(t.device().is_cpu(),"CPU operands and buffers required");
 TORCH_CHECK(g.size(0)==B && b.size(0)==B && ng.size(0)==B,"gate batch dimensions");
 TORCH_CHECK(g.scalar_type()==at::kBFloat16 && b.scalar_type()==at::kBFloat16 && ng.scalar_type()==at::kBFloat16 &&
  g.numel()==B*H*D && b.numel()==B*H && ng.numel()==B*H*D,"BF16 projected gates");
 TORCH_CHECK(g.stride(-1)==1 && b.dim()==2 && b.stride(1)==1 && ng.stride(-1)==1 &&
  (g.dim()==2 || (g.dim()==3 && g.stride(1)==D)) &&
  (ng.dim()==2 || (ng.dim()==3 && ng.stride(1)==D)),"gates must be row-contiguous");
 TORCH_CHECK(state.scalar_type()==at::kFloat && state.is_contiguous() && state.dim()==4 &&
  state.size(2)==D && state.size(3)==D,"FP32 state [slot,H,V,K]");
 TORCH_CHECK(cs.device().is_cpu() && cs.dim()==3 && cs.size(1)==C && cs.size(2)==3 &&
  (cs.scalar_type()==at::kFloat || cs.scalar_type()==at::kBFloat16),"conv state [slot,3HD,3]");
 TORCH_CHECK(idx.scalar_type()==at::kLong && idx.is_contiguous() && idx.numel()==B,"int64 slots");
 TORCH_CHECK(packed.size()==6 && packed[0].numel()==4*C && packed[2].numel()==H && packed[3].numel()==H*D,"packed constants");
 for(auto& t:packed)TORCH_CHECK(t.device().is_cpu() && t.scalar_type()==at::kFloat && t.is_contiguous(),"FP32 packed constants");
 TORCH_CHECK((packed[1].numel()==0 || packed[1].numel()==C) &&
  (packed[4].numel()==0 || packed[4].numel()==D) && (packed[5].numel()==0 || packed[5].numel()==D),"optional constants");
 TORCH_CHECK(qkv.is_contiguous() && core.is_contiguous() && output.is_contiguous() &&
  qkv.scalar_type()==at::kBFloat16 && core.scalar_type()==at::kBFloat16 && output.scalar_type()==at::kBFloat16 &&
  qkv.numel()==B*C && core.numel()==B*H*D && output.numel()==B*H*D,"caller BF16 workspace shapes");
 TORCH_CHECK(mode>=0 && mode<=3 && (style==0 || style==2) && (unroll==1 || unroll==2),"configuration");
 TORCH_CHECK(mode!=3 || B==1,"RV64 team supports B1");
 TORCH_CHECK(std::isnan(lower) || (lower>=-5 && lower<0),"safe gate bound");
 TORCH_CHECK(eps>0,"norm eps");
 const auto* ip=idx.data_ptr<int64_t>();
 for(int n=0;n<B;++n){
  TORCH_CHECK(ip[n]>=-1 && ip[n]<state.size(0) && ip[n]<cs.size(0),"slot range");
  for(int j=0;j<n;++j)TORCH_CHECK(ip[n]<0 || ip[n]!=ip[j],"duplicate active slots");
 }
 View a{x.data_ptr<BF>(),g.data_ptr<BF>(),b.data_ptr<BF>(),ng.data_ptr<BF>(),
  packed[0].data_ptr<float>(),packed[1].numel()?packed[1].data_ptr<float>():nullptr,
  packed[2].data_ptr<float>(),packed[3].data_ptr<float>(),
  packed[4].numel()?packed[4].data_ptr<float>():nullptr,packed[5].numel()?packed[5].data_ptr<float>():nullptr,
  cs.scalar_type()==at::kBFloat16?cs.data_ptr<BF>():nullptr,qkv.data_ptr<BF>(),core.data_ptr<BF>(),output.data_ptr<BF>(),
  cs.scalar_type()==at::kFloat?cs.data_ptr<float>():nullptr,state.data_ptr<float>(),
  H,B,C,x.stride(0),g.stride(0),b.stride(0),ng.stride(0),cs.stride(0),cs.stride(1),cs.stride(2),ip,float(lower),float(eps),preserve,mode!=0 && style==2};
 std::array<double,4> times{};double t=profile?ms():0;
 if(mode<=1){
  #pragma omp parallel for schedule(static)
  for(int job=0;job<B*H;++job){FTZ ftz;int n=job/H,h=job%H;
   if(ip[n]>=0)conv_head(a,n,h,nullptr);
   else for(int p=0;p<3;++p)std::fill(a.qkv+n*C+p*H*D+h*D,a.qkv+n*C+p*H*D+(h+1)*D,BF(0));
  }
  if(profile){times[0]=ms()-t;t=ms();}
  #pragma omp parallel for schedule(static)
  for(int job=0;job<B*H*4;++job){FTZ ftz;int nh=job/4,iv=job%4,n=nh/H,h=nh%H;
   alignas(64) float out[D];Operands z;
   if(ip[n]>=0){
    operands(a,n,h,nullptr,z);float* s=a.state+(ip[n]*H+h)*D*D;
    if(mode==0)tile32(s,z,iv*32,out);else recur(s,z,iv*32,32,out,style,unroll);
    for(int d=iv*32;d<(iv+1)*32;d+=16)storebf(a.co+nh*D+d,_mm512_load_ps(out+d));
   }else std::fill(a.co+nh*D+iv*32,a.co+nh*D+(iv+1)*32,BF(0));
  }
  if(profile){times[1]=ms()-t;t=ms();}
  #pragma omp parallel for schedule(static)
  for(int job=0;job<B*H;++job){FTZ ftz;int n=job/H,h=job%H;
   if(ip[n]<0){std::fill(a.out+job*D,a.out+(job+1)*D,BF(0));continue;}
   alignas(64) float out[D];for(int d=0;d<D;d+=16)_mm512_store_ps(out+d,loadbf(a.co+job*D+d));
   norm(a,n,h,out);
  }
  if(profile)times[2]=ms()-t;
 }else if(mode==2){
  #pragma omp parallel for schedule(static)
  for(int job=0;job<B*H;++job){FTZ ftz;int n=job/H,h=job%H;
   if(ip[n]<0){std::fill(a.out+job*D,a.out+(job+1)*D,BF(0));continue;}
   alignas(64) float local[3*D],out[D];Operands z;
   conv_head(a,n,h,local);operands(a,n,h,local,z);
   recur(a.state+(ip[n]*H+h)*D*D,z,0,D,out,style,unroll);norm(a,n,h,out);
  }
 }else{
  // RV64: two workers share one prepared head and exchange only squared
  // sums. Requires 64 workers so a spinning partner is always scheduled.
  TORCH_CHECK(omp_get_max_threads()==64,"RV64 requires exactly 64 OpenMP workers");
  struct alignas(64) Team {int ready=0,done=0;float partial[2];Operands z;float out[D];};
  Team team[32];
  #pragma omp parallel for schedule(static,1) num_threads(64)
  for(int job=0;job<H*2;++job){
   FTZ ftz;int h=job/2,rank=job%2;auto& shared=team[h];
   if(ip[0]<0){std::fill(a.out+h*D+rank*64,a.out+h*D+(rank+1)*64,BF(0));continue;}
   if(rank==0){
    alignas(64) float local[3*D];conv_head(a,0,h,local);operands(a,0,h,local,shared.z);
    __atomic_store_n(&shared.ready,1,__ATOMIC_RELEASE);
   }else while(!__atomic_load_n(&shared.ready,__ATOMIC_ACQUIRE))_mm_pause();
   recur(a.state+(ip[0]*H+h)*D*D,shared.z,rank*64,64,shared.out,style,unroll);
   __m512 sum=_mm512_setzero_ps();
   for(int d=rank*64;d<(rank+1)*64;d+=16){
    auto v=_mm512_load_ps(shared.out+d);if(a.preserve)v=roundbf(v);
    _mm512_store_ps(shared.out+d,v);sum=_mm512_add_ps(sum,_mm512_mul_ps(v,v));
   }
   shared.partial[rank]=_mm512_reduce_add_ps(sum);
   __atomic_fetch_add(&shared.done,1,__ATOMIC_ACQ_REL);
   while(__atomic_load_n(&shared.done,__ATOMIC_ACQUIRE)<2)_mm_pause();
   auto inv=_mm512_set1_ps(1.f/std::sqrt((shared.partial[0]+shared.partial[1])/D+a.eps));
   for(int d=rank*64;d<(rank+1)*64;d+=16){
    auto v=_mm512_mul_ps(_mm512_load_ps(shared.out+d),inv);
    if(a.nw)v=_mm512_mul_ps(v,_mm512_loadu_ps(a.nw+d));
    if(a.nb)v=_mm512_add_ps(v,_mm512_loadu_ps(a.nb+d));
    storebf(a.out+h*D+d,_mm512_mul_ps(v,sigmoid(loadbf(a.ng+h*D+d))));
   }
  }
 }
 if(profile)times[3]=ms()-t+times[0]+times[1]; // staged total; fused total
 c10::optional<at::Tensor> timing;
 if(profile){timing=at::empty({4},state.options());std::copy(times.begin(),times.end(),timing->data_ptr<float>());}
 return {output,timing};
}
void cold(const at::Tensor& buffer,const std::vector<at::Tensor>& tensors){
 TORCH_CHECK(buffer.device().is_cpu() && buffer.scalar_type()==at::kByte && buffer.is_contiguous() &&
  buffer.numel()>int64_t(1008)*1024*1024,"flush buffer must exceed twice this host's 504MiB aggregate L3");
 auto* p=buffer.data_ptr<uint8_t>();int64_t size=buffer.numel();
 #pragma omp parallel for schedule(static)
 for(int64_t i=0;i<size;i+=64){volatile uint8_t* q=p+i;*q=uint8_t(*q+1);}
 // Explicitly evict every input/state line after reset and buffer traversal.
 for(const auto& t:tensors){
  TORCH_CHECK(t.device().is_cpu(),"cold tensors on CPU");
  const char* p=(const char*)t.data_ptr();size_t bytes=t.nbytes();
  TORCH_CHECK(t.is_contiguous(),"cold expects storage-contiguous tensors");
  for(size_t i=0;i<bytes;i+=64)_mm_clflushopt((void*)(p+i));
 }
 _mm_sfence();
}

std::tuple<double,at::Tensor,at::Tensor> l1(const at::Tensor& initial,const at::Tensor& operands_in,double beta,int64_t mode,int64_t loops) {
 TORCH_CHECK(initial.scalar_type()==at::kFloat && initial.sizes()==at::IntArrayRef({32,128}) && initial.is_contiguous(),"FP32 state[32,128]");
 TORCH_CHECK(operands_in.scalar_type()==at::kFloat && operands_in.sizes()==at::IntArrayRef({4,128}) && operands_in.is_contiguous(),"FP32 q,k,v,alpha[4,128]");
 TORCH_CHECK(mode>=0 && mode<=3 && loops>0,"mode/loops");
 auto state=initial.clone();auto out=at::empty({32},initial.options());
 Operands z;const float* p=operands_in.data_ptr<float>();
 std::copy(p,p+D,z.q);std::copy(p+D,p+2*D,z.k);std::copy(p+2*D,p+3*D,z.v);std::copy(p+3*D,p+4*D,z.a);
 z.beta=float(beta);__m512 dot=_mm512_setzero_ps();
 for(int d=0;d<D;d+=16)dot=_mm512_fmadd_ps(_mm512_load_ps(z.q+d),_mm512_load_ps(z.k+d),dot);
 z.kq=_mm512_reduce_add_ps(dot);
 auto run=[&](){
  if(mode==0)tile32(state.data_ptr<float>(),z,0,out.data_ptr<float>());
  else recur(state.data_ptr<float>(),z,0,32,out.data_ptr<float>(),mode==2?2:0,mode==3?2:1);
 };
 for(int i=0;i<100;++i)run();
 const double start=ms();
 for(int64_t i=0;i<loops;++i)run();
 return {(ms()-start)/loops,state,out};
}
}
TORCH_LIBRARY(kda_decode_l1_diag,m){
 m.def("l1(Tensor state, Tensor operands, float beta, int mode, int loops) -> (float,Tensor,Tensor)");
}
TORCH_LIBRARY_IMPL(kda_decode_l1_diag,CPU,m){m.impl("l1",kda_decode_l1_diag::l1);}
