// Isolated cache experiments. Exact-control variant keeps the original loops.
#include <array>
#include <ctime>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

inline __m512 kcb_load_bf16(const BF* p) {
 return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)),16));
}
__attribute__((noinline)) void kcb_solve_16(float* __restrict__ delta,const float* __restrict__ a,const float* __restrict__ inter,const BF* __restrict__ v,const float* __restrict__ beta,int m,int C,int64_t vs,int64_t H,int h) {
 for(int value=0;value<D;value+=16)for(int i=0;i<m;++i) {
  auto b=_mm512_set1_ps(beta[int64_t(i)*H+h]);
  __m512 x0=_mm512_mul_ps(b,_mm512_sub_ps(kcb_load_bf16(v+int64_t(i)*vs+value+0),_mm512_loadu_ps(inter+i*D+value+0)));
  for(int j=0;j<i;++j) {auto c=_mm512_set1_ps(a[i*C+j]);
   x0=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*D+value+0),x0);
  }
  _mm512_storeu_ps(delta+i*D+value+0,x0);
 }
}
__attribute__((noinline)) void kcb_solve_32(float* __restrict__ delta,const float* __restrict__ a,const float* __restrict__ inter,const BF* __restrict__ v,const float* __restrict__ beta,int m,int C,int64_t vs,int64_t H,int h) {
 for(int value=0;value<D;value+=32)for(int i=0;i<m;++i) {
  auto b=_mm512_set1_ps(beta[int64_t(i)*H+h]);
  __m512 x0=_mm512_mul_ps(b,_mm512_sub_ps(kcb_load_bf16(v+int64_t(i)*vs+value+0),_mm512_loadu_ps(inter+i*D+value+0)));
  __m512 x1=_mm512_mul_ps(b,_mm512_sub_ps(kcb_load_bf16(v+int64_t(i)*vs+value+16),_mm512_loadu_ps(inter+i*D+value+16)));
  for(int j=0;j<i;++j) {auto c=_mm512_set1_ps(a[i*C+j]);
   x0=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*D+value+0),x0);
   x1=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*D+value+16),x1);
  }
  _mm512_storeu_ps(delta+i*D+value+0,x0);
  _mm512_storeu_ps(delta+i*D+value+16,x1);
 }
}
__attribute__((noinline)) void kcb_solve_64(float* __restrict__ delta,const float* __restrict__ a,const float* __restrict__ inter,const BF* __restrict__ v,const float* __restrict__ beta,int m,int C,int64_t vs,int64_t H,int h) {
 for(int value=0;value<D;value+=64)for(int i=0;i<m;++i) {
  auto b=_mm512_set1_ps(beta[int64_t(i)*H+h]);
  __m512 x0=_mm512_mul_ps(b,_mm512_sub_ps(kcb_load_bf16(v+int64_t(i)*vs+value+0),_mm512_loadu_ps(inter+i*D+value+0)));
  __m512 x1=_mm512_mul_ps(b,_mm512_sub_ps(kcb_load_bf16(v+int64_t(i)*vs+value+16),_mm512_loadu_ps(inter+i*D+value+16)));
  __m512 x2=_mm512_mul_ps(b,_mm512_sub_ps(kcb_load_bf16(v+int64_t(i)*vs+value+32),_mm512_loadu_ps(inter+i*D+value+32)));
  __m512 x3=_mm512_mul_ps(b,_mm512_sub_ps(kcb_load_bf16(v+int64_t(i)*vs+value+48),_mm512_loadu_ps(inter+i*D+value+48)));
  for(int j=0;j<i;++j) {auto c=_mm512_set1_ps(a[i*C+j]);
   x0=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*D+value+0),x0);
   x1=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*D+value+16),x1);
   x2=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*D+value+32),x2);
   x3=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*D+value+48),x3);
  }
  _mm512_storeu_ps(delta+i*D+value+0,x0);
  _mm512_storeu_ps(delta+i*D+value+16,x1);
  _mm512_storeu_ps(delta+i*D+value+32,x2);
  _mm512_storeu_ps(delta+i*D+value+48,x3);
 }
}
__attribute__((noinline)) void kcb_solve_128(float* __restrict__ delta,const float* __restrict__ a,const float* __restrict__ inter,const BF* __restrict__ v,const float* __restrict__ beta,int m,int C,int64_t vs,int64_t H,int h) {
 for(int value=0;value<D;value+=128)for(int i=0;i<m;++i) {
  auto b=_mm512_set1_ps(beta[int64_t(i)*H+h]);
  __m512 x0=_mm512_mul_ps(b,_mm512_sub_ps(kcb_load_bf16(v+int64_t(i)*vs+value+0),_mm512_loadu_ps(inter+i*D+value+0)));
  __m512 x1=_mm512_mul_ps(b,_mm512_sub_ps(kcb_load_bf16(v+int64_t(i)*vs+value+16),_mm512_loadu_ps(inter+i*D+value+16)));
  __m512 x2=_mm512_mul_ps(b,_mm512_sub_ps(kcb_load_bf16(v+int64_t(i)*vs+value+32),_mm512_loadu_ps(inter+i*D+value+32)));
  __m512 x3=_mm512_mul_ps(b,_mm512_sub_ps(kcb_load_bf16(v+int64_t(i)*vs+value+48),_mm512_loadu_ps(inter+i*D+value+48)));
  __m512 x4=_mm512_mul_ps(b,_mm512_sub_ps(kcb_load_bf16(v+int64_t(i)*vs+value+64),_mm512_loadu_ps(inter+i*D+value+64)));
  __m512 x5=_mm512_mul_ps(b,_mm512_sub_ps(kcb_load_bf16(v+int64_t(i)*vs+value+80),_mm512_loadu_ps(inter+i*D+value+80)));
  __m512 x6=_mm512_mul_ps(b,_mm512_sub_ps(kcb_load_bf16(v+int64_t(i)*vs+value+96),_mm512_loadu_ps(inter+i*D+value+96)));
  __m512 x7=_mm512_mul_ps(b,_mm512_sub_ps(kcb_load_bf16(v+int64_t(i)*vs+value+112),_mm512_loadu_ps(inter+i*D+value+112)));
  for(int j=0;j<i;++j) {auto c=_mm512_set1_ps(a[i*C+j]);
   x0=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*D+value+0),x0);
   x1=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*D+value+16),x1);
   x2=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*D+value+32),x2);
   x3=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*D+value+48),x3);
   x4=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*D+value+64),x4);
   x5=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*D+value+80),x5);
   x6=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*D+value+96),x6);
   x7=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*D+value+112),x7);
  }
  _mm512_storeu_ps(delta+i*D+value+0,x0);
  _mm512_storeu_ps(delta+i*D+value+16,x1);
  _mm512_storeu_ps(delta+i*D+value+32,x2);
  _mm512_storeu_ps(delta+i*D+value+48,x3);
  _mm512_storeu_ps(delta+i*D+value+64,x4);
  _mm512_storeu_ps(delta+i*D+value+80,x5);
  _mm512_storeu_ps(delta+i*D+value+96,x6);
  _mm512_storeu_ps(delta+i*D+value+112,x7);
 }
}
__attribute__((noinline)) void kcb_coeff_regs(float* __restrict__ coeff,float* __restrict__ a,const float* __restrict__ q,const float* __restrict__ k,const float* __restrict__ e,const float* __restrict__ beta,int m,int C,int64_t H,int h) {
 for(int i=0;i<m;++i) {
  __m512 q0=_mm512_loadu_ps(q+i*D+0),k0=_mm512_loadu_ps(k+i*D+0),e0=_mm512_set1_ps(1.f);
  __m512 q1=_mm512_loadu_ps(q+i*D+16),k1=_mm512_loadu_ps(k+i*D+16),e1=_mm512_set1_ps(1.f);
  __m512 q2=_mm512_loadu_ps(q+i*D+32),k2=_mm512_loadu_ps(k+i*D+32),e2=_mm512_set1_ps(1.f);
  __m512 q3=_mm512_loadu_ps(q+i*D+48),k3=_mm512_loadu_ps(k+i*D+48),e3=_mm512_set1_ps(1.f);
  __m512 q4=_mm512_loadu_ps(q+i*D+64),k4=_mm512_loadu_ps(k+i*D+64),e4=_mm512_set1_ps(1.f);
  __m512 q5=_mm512_loadu_ps(q+i*D+80),k5=_mm512_loadu_ps(k+i*D+80),e5=_mm512_set1_ps(1.f);
  __m512 q6=_mm512_loadu_ps(q+i*D+96),k6=_mm512_loadu_ps(k+i*D+96),e6=_mm512_set1_ps(1.f);
  __m512 q7=_mm512_loadu_ps(q+i*D+112),k7=_mm512_loadu_ps(k+i*D+112),e7=_mm512_set1_ps(1.f);
  for(int j=i;j>=0;--j) {
   __m512 aq=_mm512_setzero_ps(),ak=_mm512_setzero_ps(),w;
   if(j<i)e0=_mm512_mul_ps(e0,_mm512_loadu_ps(e+(j+1)*D+0));
   w=_mm512_mul_ps(e0,_mm512_loadu_ps(k+j*D+0));
   aq=_mm512_fmadd_ps(q0,w,aq);ak=_mm512_fmadd_ps(k0,w,ak);
   if(j<i)e1=_mm512_mul_ps(e1,_mm512_loadu_ps(e+(j+1)*D+16));
   w=_mm512_mul_ps(e1,_mm512_loadu_ps(k+j*D+16));
   aq=_mm512_fmadd_ps(q1,w,aq);ak=_mm512_fmadd_ps(k1,w,ak);
   if(j<i)e2=_mm512_mul_ps(e2,_mm512_loadu_ps(e+(j+1)*D+32));
   w=_mm512_mul_ps(e2,_mm512_loadu_ps(k+j*D+32));
   aq=_mm512_fmadd_ps(q2,w,aq);ak=_mm512_fmadd_ps(k2,w,ak);
   if(j<i)e3=_mm512_mul_ps(e3,_mm512_loadu_ps(e+(j+1)*D+48));
   w=_mm512_mul_ps(e3,_mm512_loadu_ps(k+j*D+48));
   aq=_mm512_fmadd_ps(q3,w,aq);ak=_mm512_fmadd_ps(k3,w,ak);
   if(j<i)e4=_mm512_mul_ps(e4,_mm512_loadu_ps(e+(j+1)*D+64));
   w=_mm512_mul_ps(e4,_mm512_loadu_ps(k+j*D+64));
   aq=_mm512_fmadd_ps(q4,w,aq);ak=_mm512_fmadd_ps(k4,w,ak);
   if(j<i)e5=_mm512_mul_ps(e5,_mm512_loadu_ps(e+(j+1)*D+80));
   w=_mm512_mul_ps(e5,_mm512_loadu_ps(k+j*D+80));
   aq=_mm512_fmadd_ps(q5,w,aq);ak=_mm512_fmadd_ps(k5,w,ak);
   if(j<i)e6=_mm512_mul_ps(e6,_mm512_loadu_ps(e+(j+1)*D+96));
   w=_mm512_mul_ps(e6,_mm512_loadu_ps(k+j*D+96));
   aq=_mm512_fmadd_ps(q6,w,aq);ak=_mm512_fmadd_ps(k6,w,ak);
   if(j<i)e7=_mm512_mul_ps(e7,_mm512_loadu_ps(e+(j+1)*D+112));
   w=_mm512_mul_ps(e7,_mm512_loadu_ps(k+j*D+112));
   aq=_mm512_fmadd_ps(q7,w,aq);ak=_mm512_fmadd_ps(k7,w,ak);
   coeff[i*C+j]=_mm512_reduce_add_ps(aq);
   if(j<i)a[i*C+j]=beta[int64_t(i)*H+h]*_mm512_reduce_add_ps(ak);
  }
 }
}
__attribute__((noinline)) void kcb_coeff_barrier(float* __restrict__ coeff,float* __restrict__ a,const float* __restrict__ q,const float* __restrict__ k,const float* __restrict__ e,const float* __restrict__ beta,int m,int C,int64_t H,int h) {
 for(int i=0;i<m;++i) {
  __m512 q0=_mm512_loadu_ps(q+i*D+0),k0=_mm512_loadu_ps(k+i*D+0),e0=_mm512_set1_ps(1.f);
  __m512 q1=_mm512_loadu_ps(q+i*D+16),k1=_mm512_loadu_ps(k+i*D+16),e1=_mm512_set1_ps(1.f);
  __m512 q2=_mm512_loadu_ps(q+i*D+32),k2=_mm512_loadu_ps(k+i*D+32),e2=_mm512_set1_ps(1.f);
  __m512 q3=_mm512_loadu_ps(q+i*D+48),k3=_mm512_loadu_ps(k+i*D+48),e3=_mm512_set1_ps(1.f);
  __m512 q4=_mm512_loadu_ps(q+i*D+64),k4=_mm512_loadu_ps(k+i*D+64),e4=_mm512_set1_ps(1.f);
  __m512 q5=_mm512_loadu_ps(q+i*D+80),k5=_mm512_loadu_ps(k+i*D+80),e5=_mm512_set1_ps(1.f);
  __m512 q6=_mm512_loadu_ps(q+i*D+96),k6=_mm512_loadu_ps(k+i*D+96),e6=_mm512_set1_ps(1.f);
  __m512 q7=_mm512_loadu_ps(q+i*D+112),k7=_mm512_loadu_ps(k+i*D+112),e7=_mm512_set1_ps(1.f);
  for(int j=i;j>=0;--j) {
   __m512 aq=_mm512_setzero_ps(),ak=_mm512_setzero_ps(),w;
   if(j<i)e0=_mm512_mul_ps(e0,_mm512_loadu_ps(e+(j+1)*D+0));
   w=_mm512_mul_ps(e0,_mm512_loadu_ps(k+j*D+0));
   aq=_mm512_fmadd_ps(q0,w,aq);ak=_mm512_fmadd_ps(k0,w,ak);
   asm volatile("" : "+v"(aq),"+v"(ak) : : "memory");
   if(j<i)e1=_mm512_mul_ps(e1,_mm512_loadu_ps(e+(j+1)*D+16));
   w=_mm512_mul_ps(e1,_mm512_loadu_ps(k+j*D+16));
   aq=_mm512_fmadd_ps(q1,w,aq);ak=_mm512_fmadd_ps(k1,w,ak);
   asm volatile("" : "+v"(aq),"+v"(ak) : : "memory");
   if(j<i)e2=_mm512_mul_ps(e2,_mm512_loadu_ps(e+(j+1)*D+32));
   w=_mm512_mul_ps(e2,_mm512_loadu_ps(k+j*D+32));
   aq=_mm512_fmadd_ps(q2,w,aq);ak=_mm512_fmadd_ps(k2,w,ak);
   asm volatile("" : "+v"(aq),"+v"(ak) : : "memory");
   if(j<i)e3=_mm512_mul_ps(e3,_mm512_loadu_ps(e+(j+1)*D+48));
   w=_mm512_mul_ps(e3,_mm512_loadu_ps(k+j*D+48));
   aq=_mm512_fmadd_ps(q3,w,aq);ak=_mm512_fmadd_ps(k3,w,ak);
   asm volatile("" : "+v"(aq),"+v"(ak) : : "memory");
   if(j<i)e4=_mm512_mul_ps(e4,_mm512_loadu_ps(e+(j+1)*D+64));
   w=_mm512_mul_ps(e4,_mm512_loadu_ps(k+j*D+64));
   aq=_mm512_fmadd_ps(q4,w,aq);ak=_mm512_fmadd_ps(k4,w,ak);
   asm volatile("" : "+v"(aq),"+v"(ak) : : "memory");
   if(j<i)e5=_mm512_mul_ps(e5,_mm512_loadu_ps(e+(j+1)*D+80));
   w=_mm512_mul_ps(e5,_mm512_loadu_ps(k+j*D+80));
   aq=_mm512_fmadd_ps(q5,w,aq);ak=_mm512_fmadd_ps(k5,w,ak);
   asm volatile("" : "+v"(aq),"+v"(ak) : : "memory");
   if(j<i)e6=_mm512_mul_ps(e6,_mm512_loadu_ps(e+(j+1)*D+96));
   w=_mm512_mul_ps(e6,_mm512_loadu_ps(k+j*D+96));
   aq=_mm512_fmadd_ps(q6,w,aq);ak=_mm512_fmadd_ps(k6,w,ak);
   asm volatile("" : "+v"(aq),"+v"(ak) : : "memory");
   if(j<i)e7=_mm512_mul_ps(e7,_mm512_loadu_ps(e+(j+1)*D+112));
   w=_mm512_mul_ps(e7,_mm512_loadu_ps(k+j*D+112));
   aq=_mm512_fmadd_ps(q7,w,aq);ak=_mm512_fmadd_ps(k7,w,ak);
   asm volatile("" : "+v"(aq),"+v"(ak) : : "memory");
   coeff[i*C+j]=_mm512_reduce_add_ps(aq);
   if(j<i)a[i*C+j]=beta[int64_t(i)*H+h]*_mm512_reduce_add_ps(ak);
  }
 }
}
__attribute__((noinline)) void kcb_incoming_bf16(BF* __restrict__ rb,const float* __restrict__ q,const float* __restrict__ k,const float* __restrict__ e,int m,float* __restrict__ cumulative) {
 for(int i=0;i<m;++i)for(int d=0;d<D;d+=16) {
  auto live=_mm512_mul_ps(_mm512_load_ps(cumulative+d),_mm512_loadu_ps(e+i*D+d));
  _mm512_store_ps(cumulative+d,live);
  _mm256_storeu_si256((__m256i*)(rb+i*D+d),(__m256i)_mm512_cvtneps_pbh(_mm512_mul_ps(_mm512_loadu_ps(k+i*D+d),live)));
  _mm256_storeu_si256((__m256i*)(rb+(m+i)*D+d),(__m256i)_mm512_cvtneps_pbh(_mm512_mul_ps(_mm512_loadu_ps(q+i*D+d),live)));
 }
}
#ifdef KCB_PROFILE
constexpr int KCB_NPHASE=13,KCB_FIELDS=23;
static thread_local at::Tensor kcb_last_profile;
static inline double kcb_clock(clockid_t id=CLOCK_MONOTONIC_RAW){timespec t;clock_gettime(id,&t);return t.tv_sec+1e-9*t.tv_nsec;}
struct KCTrace {
 at::Tensor rows;double start;
 KCTrace(int64_t tasks):rows(at::zeros({tasks,KCB_FIELDS},at::TensorOptions().dtype(at::kDouble))),start(kcb_clock()){kcb_last_profile=rows;}
};
struct KCWorker {
 double* out;double begin,cpu_begin,last;std::array<double,KCB_NPHASE> phases{};rusage before{};int64_t chunks=0;
 KCWorker(KCTrace& trace,int64_t lo,int64_t hi):out(trace.rows.data_ptr<double>()+lo*KCB_FIELDS) {
  begin=last=kcb_clock();cpu_begin=kcb_clock(CLOCK_THREAD_CPUTIME_ID);getrusage(RUSAGE_THREAD,&before);
  out[0]=lo;out[1]=hi;out[2]=sched_getcpu();out[3]=syscall(SYS_gettid);out[4]=begin-trace.start;
 }
 void reset(){last=kcb_clock();++chunks;}
 void tick(int p){double now=kcb_clock();phases[p]+=now-last;last=now;}
 ~KCWorker(){
  rusage after;getrusage(RUSAGE_THREAD,&after);
  out[5]=kcb_clock()-begin;out[6]=kcb_clock(CLOCK_THREAD_CPUTIME_ID)-cpu_begin;
  out[7]=after.ru_nvcsw-before.ru_nvcsw;out[8]=after.ru_nivcsw-before.ru_nivcsw;out[9]=chunks;
  for(int p=0;p<KCB_NPHASE;++p)out[10+p]=phases[p];
 }
};
#define KCB_TRACE(n) KCTrace kcb_trace(n)
#define KCB_BEGIN() KCWorker kcb_worker(kcb_trace,lo,hi)
#define KCB_TICK(p) kcb_worker.tick(p)
#define KCB_RESET() kcb_worker.reset()
#else
#define KCB_TRACE(n)
#define KCB_BEGIN()
#define KCB_TICK(p)
#define KCB_RESET()
#endif
