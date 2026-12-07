#include <ATen/ATen.h>
#include <ATen/native/CPUBlas.h>
#include <torch/library.h>
at::Tensor probe(const at::Tensor&a,const at::Tensor&b,int64_t ldout,int64_t ldb){
 const int M=a.size(0),N=b.size(1),K=b.size(0);
 std::vector<at::BFloat16> packed(int64_t(K)*std::max({N,int(ldout),int(ldb)})*2,at::BFloat16(0.f));
 at::native::cpublas::pack(K,N,N,ldout,at::kBFloat16,at::kBFloat16,b.data_ptr<at::BFloat16>(),packed.data());
 auto c=at::empty({M,N},a.options().dtype(at::kFloat));
 at::native::cpublas::brgemm(M,N,K,K,ldb,N,false,a.data_ptr<at::BFloat16>(),packed.data(),c.data_ptr<float>());
 at::native::cpublas::brgemm_release();return c;
}
TORCH_LIBRARY(kda_primitive_probe,m){m.def("forward(Tensor a, Tensor b, int ldout, int ldb) -> Tensor");}
TORCH_LIBRARY_IMPL(kda_primitive_probe,CPU,m){m.impl("forward",probe);}
