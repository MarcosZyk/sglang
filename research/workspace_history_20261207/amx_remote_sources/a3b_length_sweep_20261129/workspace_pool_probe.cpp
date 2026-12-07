#include <torch/extension.h>
#include <c10/mobile/CPUCachingAllocator.h>
#include <ATen/ATen.h>
#include <cstdint>
#include <tuple>
#include <sys/resource.h>

int64_t faults() { struct rusage r; getrusage(RUSAGE_SELF,&r); return r.ru_minflt; }
std::tuple<int64_t,int64_t,int64_t,int64_t> probe(int64_t bytes) {
  c10::CPUCachingAllocator cache;
  uintptr_t first=0,second=0;
  int64_t start=faults(),after_first=0,after_second=0;
  {
    c10::WithCPUCachingAllocatorGuard guard(&cache);
    auto x=at::empty({bytes},at::TensorOptions().device(at::kCPU).dtype(at::kByte));
    first=reinterpret_cast<uintptr_t>(x.data_ptr());
    x.zero_();
  }
  after_first=faults();
  {
    c10::WithCPUCachingAllocatorGuard guard(&cache);
    auto x=at::empty({bytes},at::TensorOptions().device(at::kCPU).dtype(at::kByte));
    second=reinterpret_cast<uintptr_t>(x.data_ptr());
    x.zero_();
  }
  after_second=faults();
  return {static_cast<int64_t>(first),static_cast<int64_t>(second),after_first-start,after_second-after_first};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) { m.def("probe",&probe); }
