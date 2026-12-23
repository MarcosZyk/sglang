// Shared floating-point control for all CPU benchmark workers.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>
#include <immintrin.h>
#include <omp.h>
#include <sched.h>
#include <cstdint>
#include <cstring>
namespace kda_float_env {
constexpr unsigned mask=0x8040; // FTZ bit15, DAZ bit6.
at::Tensor workers(bool change,bool enabled) {
  int count=at::get_num_threads();
  auto result=at::empty({count,4},at::TensorOptions().dtype(at::kLong));
  if(change) {unsigned csr=_mm_getcsr();_mm_setcsr(enabled?(csr|mask):(csr&~mask));}
  #pragma omp parallel num_threads(count)
  {
    if(change) {unsigned csr=_mm_getcsr();_mm_setcsr(enabled?(csr|mask):(csr&~mask));}
    auto row=result.data_ptr<int64_t>()+omp_get_thread_num()*4;
    cpu_set_t affinity;CPU_ZERO(&affinity);sched_getaffinity(0,sizeof(affinity),&affinity);
    row[0]=sched_getcpu();row[1]=CPU_COUNT(&affinity);
    row[2]=_mm_getcsr();row[3]=omp_get_num_threads();
  }
  return result;
}
at::Tensor set(bool enabled){return workers(true,enabled);}
at::Tensor probe(){return workers(false,false);}
int64_t caller(){return _mm_getcsr();}
// Bit classification remains valid even while DAZ is enabled.
int64_t subnormal_count(const at::Tensor& input) {
  TORCH_CHECK(input.device().is_cpu()&&input.scalar_type()==at::kFloat,"CPU FP32");
  auto flat=input.contiguous();const auto* data=flat.data_ptr<float>();
  int64_t count=0;
  for(int64_t i=0;i<flat.numel();++i) {
    uint32_t bits;std::memcpy(&bits,data+i,sizeof(bits));bits&=0x7fffffff;
    count+=(bits!=0&&bits<0x00800000);
  }
  return count;
}
}
TORCH_LIBRARY(kda_float_env,m) {
  m.def("set(bool enabled) -> Tensor",kda_float_env::set);
  m.def("probe() -> Tensor",kda_float_env::probe);
  m.def("caller() -> int",kda_float_env::caller);
  m.def("subnormal_count(Tensor input) -> int",kda_float_env::subnormal_count);
}
