#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/cpu/vec/vec.h>
#include <torch/library.h>
#include <immintrin.h>
#include <vector>
#include <cmath>
using BF=at::BFloat16;constexpr int D=128;
struct ProbeFTZ{unsigned old;ProbeFTZ():old(_mm_getcsr()){_mm_setcsr(old|0x8040);}~ProbeFTZ(){_mm_setcsr(old);}};
inline void probe_norm_row(float* qn,float* kn,float* eg,const BF* q,const BF* k,const float* g){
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

void kcc_coeff_regs(float*,float*,const float*,const float*,const float*,const float*,int,int,int64_t,int);
void kcc_solve_32(float*,const float*,const float*,const BF*,const float*,int,int,int64_t,int64_t,int,int);
void kcc_solve_64(float*,const float*,const float*,const BF*,const float*,int,int,int64_t,int64_t,int,int);
void kcc_solve_128(float*,const float*,const float*,const BF*,const float*,int,int,int64_t,int64_t,int,int);
at::Tensor probe_prepare(const at::Tensor& q,const at::Tensor& k,const at::Tensor& g,const at::Tensor& beta){
 TORCH_CHECK(q.device().is_cpu()&&q.scalar_type()==at::kBFloat16&&q.dim()==3&&q.size(2)==D&&q.is_contiguous(),"CPU BF16 q[C,H,128]");
 TORCH_CHECK(k.sizes()==q.sizes()&&k.scalar_type()==at::kBFloat16&&k.is_contiguous()&&g.sizes()==q.sizes()&&g.scalar_type()==at::kFloat&&g.is_contiguous(),"k/g");
 int C=q.size(0),H=q.size(1);TORCH_CHECK(beta.scalar_type()==at::kFloat&&beta.is_contiguous()&&beta.sizes()==at::IntArrayRef({C,H}),"beta");
 auto result=at::zeros({H,C,C},g.options());auto qp=q.data_ptr<BF>(),kp=k.data_ptr<BF>();auto gp=g.data_ptr<float>(),bp=beta.data_ptr<float>(),ap=result.data_ptr<float>();
 at::parallel_for(0,H,0,[&](int64_t lo,int64_t hi){ProbeFTZ scope;std::vector<float> qn(C*D),kn(C*D),e(C*D),coeff(C*C);
  for(int h=lo;h<hi;++h){for(int i=0;i<C;++i)probe_norm_row(qn.data()+i*D,kn.data()+i*D,e.data()+i*D,qp+(i*H+h)*D,kp+(i*H+h)*D,gp+(i*H+h)*D);
   kcc_coeff_regs(coeff.data(),ap+h*C*C,qn.data(),kn.data(),e.data(),bp,C,C,H,h);}
 });return result;
}
at::Tensor probe_solve(const at::Tensor& a,const at::Tensor& inter,const at::Tensor& v,const at::Tensor& beta,const at::Tensor& scratch,int64_t ld,int64_t panel,int64_t iterations){
 TORCH_CHECK(a.device().is_cpu()&&a.scalar_type()==at::kFloat&&a.dim()==3&&a.size(1)==a.size(2)&&a.is_contiguous(),"A[H,C,C]");
 int H=a.size(0),C=a.size(1);TORCH_CHECK(C==32||C==64||C==128,"C32/64/128");
 TORCH_CHECK(inter.scalar_type()==at::kFloat&&inter.is_contiguous()&&inter.sizes()==at::IntArrayRef({H,C,D}),"incoming[H,C,128]");
 TORCH_CHECK(v.scalar_type()==at::kBFloat16&&v.is_contiguous()&&v.sizes()==at::IntArrayRef({C,H,D}),"BF16 values");
 TORCH_CHECK(beta.scalar_type()==at::kFloat&&beta.is_contiguous()&&beta.sizes()==at::IntArrayRef({C,H}),"beta");
 TORCH_CHECK(scratch.scalar_type()==at::kFloat&&scratch.dim()==2&&scratch.size(0)==H&&scratch.size(1)>=C*(D+16)&&scratch.is_contiguous(),"shared backing allocation");
 TORCH_CHECK(ld==D||ld==D+16,"stride128/144");TORCH_CHECK(panel==32||panel==64||panel==128,"value panel");TORCH_CHECK(iterations>=1&&iterations<=128,"iterations1..128");
 auto ap=a.data_ptr<float>(),ip=inter.data_ptr<float>(),bp=beta.data_ptr<float>(),dp=scratch.data_ptr<float>();auto vp=v.data_ptr<BF>();int64_t stride=scratch.size(1);
 TORCH_CHECK(uintptr_t(dp)%64==0&&stride*4%64==0,"same aligned backing pointer for each head");
 at::parallel_for(0,H,0,[&](int64_t lo,int64_t hi){ProbeFTZ scope;
  for(int h=lo;h<hi;++h)for(int j=0;j<iterations;++j){
   if(panel==128)kcc_solve_128(dp+h*stride,ap+h*C*C,ip+h*C*D,vp+h*D,bp,C,C,H*D,H,h,ld);
   else if(panel==64)kcc_solve_64(dp+h*stride,ap+h*C*C,ip+h*C*D,vp+h*D,bp,C,C,H*D,H,h,ld);
   else kcc_solve_32(dp+h*stride,ap+h*C*C,ip+h*C*D,vp+h*D,bp,C,C,H*D,H,h,ld);
  }
 });return scratch;
}
TORCH_LIBRARY(kda_layout_probe,m){
 m.def("prepare(Tensor q, Tensor k, Tensor g, Tensor beta) -> Tensor");
 m.def("solve(Tensor a, Tensor inter, Tensor v, Tensor beta, Tensor(a!) scratch, int ld, int panel, int iterations) -> Tensor(a!)");
}
TORCH_LIBRARY_IMPL(kda_layout_probe,CPU,m){m.impl("prepare",probe_prepare);m.impl("solve",probe_solve);}
