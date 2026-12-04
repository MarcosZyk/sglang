#include <ATen/ATen.h>
#include <ATen/native/CPUBlas.h>
#include <torch/library.h>
namespace kda_worker_brgemm {
at::Tensor run(int64_t stage) {
 TORCH_CHECK(stage>=0 && stage<3,"stage 0..2");
 const int M=stage==0?64:(stage==1?32:64);
 const int N=stage==2?128:64;
 const int K=stage==0?128:32;
 auto a=at::zeros({M,K},at::TensorOptions().dtype(at::kBFloat16));
 auto b=at::zeros({K,N},a.options());
 auto c=at::zeros({M,N},a.options().dtype(at::kFloat));
 at::native::cpublas::brgemm(M,N,K,K,N,N,stage>0,a.data_ptr<at::BFloat16>(),b.data_ptr<at::BFloat16>(),c.data_ptr<float>());
 at::native::cpublas::brgemm_release();
 return c;
}
}
TORCH_LIBRARY(kda_worker_brgemm,m) {m.def("run(int stage) -> Tensor");m.impl("run",kda_worker_brgemm::run);}
