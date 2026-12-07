#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/cpu/vec/vec.h>
#include <torch/library.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
using BF = at::BFloat16;
using V = at::vec::Vectorized<float>;

at::Tensor silu_cast(const at::Tensor& x, int64_t grain) {
  TORCH_CHECK(x.device().is_cpu() && x.scalar_type() == at::kFloat && x.is_contiguous(),
              "expected contiguous CPU FP32");
  auto out = at::empty(x.sizes(), x.options().dtype(at::kBFloat16));
  auto src = x.data_ptr<float>();
  auto dst = out.data_ptr<BF>();
  const int64_t n = x.numel();
  const int64_t width = V::size();
  const int64_t blocks = n / width;
  grain = std::max<int64_t>(1, grain / width);
  at::parallel_for(0, blocks, grain, [&](int64_t begin, int64_t end) {
    alignas(64) float tmp[V::size()];
    const V one(1.0f);
    for (int64_t block = begin; block < end; ++block) {
      const int64_t i = block * width;
      V v = V::loadu(src + i);
      V y = v / (one + (-v).exp());
      y.store(tmp);
      for (int j = 0; j < V::size(); ++j) dst[i + j] = BF(tmp[j]);
    }
  });
  for (int64_t i = blocks * width; i < n; ++i) {
    float v = src[i];
    dst[i] = BF(v / (1.0f + std::exp(-v)));
  }
  return out;
}
}

TORCH_LIBRARY(kda_silu_cast_20261127, m) {
  m.def("run(Tensor x, int grain=16384) -> Tensor");
}
TORCH_LIBRARY_IMPL(kda_silu_cast_20261127, CPU, m) {
  m.impl("run", silu_cast);
}
