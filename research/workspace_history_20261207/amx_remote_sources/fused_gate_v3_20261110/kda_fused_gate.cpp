// V3: only grain policy differs from v2; small work remains on the caller.
// Isolated raw-gate materialization prototype; no primary KDA registrations.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/cpu/vec/vec.h>
#include <torch/library.h>
#include <immintrin.h>
#include <cstdint>

namespace kda_fused_gate_private_v3_20261110 {
using BF = at::BFloat16;
using Vec = at::vec::Vectorized<float>;
constexpr int64_t H = 32, D = 128;

at::Tensor gate(const at::Tensor& raw, const at::Tensor& bias,
                const at::Tensor& factor, double bound) {
  TORCH_CHECK(raw.device().is_cpu() && raw.scalar_type()==at::kBFloat16 &&
              raw.dim()==3 && raw.size(1)==H && raw.size(2)==D,
              "raw: CPU BF16 [T,32,128]");
  TORCH_CHECK(raw.stride(0)>=0 && raw.stride(1)>=0 && raw.stride(2)>=0,
              "nonnegative raw strides required");
  TORCH_CHECK(bias.device().is_cpu() && bias.scalar_type()==at::kFloat &&
              bias.dim()==2 && bias.size(0)==H && bias.size(1)==D &&
              bias.is_contiguous(), "bias: contiguous CPU FP32 [32,128]");
  TORCH_CHECK(factor.device().is_cpu() && factor.scalar_type()==at::kFloat &&
              factor.dim()==1 && factor.size(0)==H && factor.is_contiguous(),
              "factor: contiguous CPU FP32 [32], precomputed by Torch");
  TORCH_CHECK(bound==-5.0, "this prototype covers exactly safe bound -5");
  static_assert(Vec::size()==16, "AVX512 FP32 vector required");
  auto out = at::empty(raw.sizes(), raw.options().dtype(at::kFloat));
  const auto* r = raw.data_ptr<BF>();
  const auto* b = bias.data_ptr<float>();
  const auto* f = factor.data_ptr<float>();
  auto* o = out.data_ptr<float>();
  const int64_t s0=raw.stride(0),s1=raw.stride(1),s2=raw.stride(2);
  const Vec one(1.f),scale(-5.f);
  // Each row is independent; parallel ownership never intersects output rows.
  const int64_t rows=raw.size(0)*H;
  const int64_t grain=(rows*D<=32768)?std::max<int64_t>(1,rows):1;
  at::parallel_for(0,rows,grain,[&](int64_t lo,int64_t hi){
    alignas(64) float gathered[16];
    for (int64_t row=lo;row<hi;++row) {
      const int64_t t=row/H,h=row%H;
      const auto* src=r+t*s0+h*s1;
      const Vec fac(f[h]);
      for(int64_t d=0;d<D;d+=16) {
        Vec x;
        if(s2==1) {
          // Exact BF16-to-FP32 widening: unchanged sign/exponent/mantissa bits.
          const __m256i packed=_mm256_loadu_si256(
              reinterpret_cast<const __m256i*>(src+d));
          const __m512i widened=_mm512_slli_epi32(
              _mm512_cvtepu16_epi32(packed),16);
          x=Vec(_mm512_castsi512_ps(widened));
        } else {
          for(int lane=0;lane<16;++lane)gathered[lane]=float(src[(d+lane)*s2]);
          x=Vec::loadu(gathered);
        }
        // Separate, ordered FP32 add/mul; contraction/reassociation disabled.
        const Vec shifted=x+Vec::loadu(b+h*D+d);
        const Vec z=fac*shifted;
        const Vec e=z.neg().exp();
        const Vec probability=one/(one+e);
        const Vec result=probability*scale;
        result.store(o+row*D+d);
      }
    }
  });
  return out;
}
} // namespace kda_fused_gate_private_v3_20261110

TORCH_LIBRARY(kda_fused_gate_probe_v3_20261110,m) {
  m.def("gate(Tensor raw, Tensor bias, Tensor factor, float bound) -> Tensor");
}
TORCH_LIBRARY_IMPL(kda_fused_gate_probe_v3_20261110,CPU,m) {
  m.impl("gate",kda_fused_gate_private_v3_20261110::gate);
}
