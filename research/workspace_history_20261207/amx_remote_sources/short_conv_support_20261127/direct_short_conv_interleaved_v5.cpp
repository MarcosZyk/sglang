#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <c10/util/BFloat16.h>
#include <torch/library.h>
#include <algorithm>
#include <cstdint>
#include <immintrin.h>
#include <vector>

namespace {
using BF16 = c10::BFloat16;

std::vector<int64_t> long_values(const at::Tensor& x) {
    auto y = x.to(at::kLong).contiguous();
    const auto* ptr = y.data_ptr<int64_t>();
    return std::vector<int64_t>(ptr, ptr + y.numel());
}

#if defined(__AVX512F__)
inline __m512 load_bf16x16(const BF16* src) {
    const __m256i bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bits), 16));
}
inline __m512 bf16_low_to_fp32(__m512i bits) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(
        _mm512_and_si512(bits, _mm512_set1_epi32(0xffff)), 16));
}
inline __m512 bf16_high_to_fp32(__m512i bits) {
    return _mm512_castsi512_ps(_mm512_and_si512(
        bits, _mm512_set1_epi32(static_cast<int>(0xffff0000u))));
}
#endif

at::Tensor decode(const at::Tensor& x, const at::Tensor& packed_weight,
                  const at::Tensor& bias, const at::Tensor& states,
                  const at::Tensor& conv_state_indices, int64_t channel_grain,
                  int64_t vector_mode) {
    TORCH_CHECK(x.device().is_cpu() && x.scalar_type() == at::kBFloat16 &&
                x.dim() == 2 && x.stride(1) == 1 && x.stride(0) >= x.size(1),
                "x must be channel-contiguous CPU BF16 [B,C]");
    const int64_t batch = x.size(0), channels = x.size(1);
    TORCH_CHECK(packed_weight.device().is_cpu() &&
                packed_weight.scalar_type() == at::kFloat &&
                packed_weight.dim() == 2 && packed_weight.is_contiguous() &&
                packed_weight.size(0) == 4 && packed_weight.size(1) == channels,
                "packed weights must be CPU FP32 [4,C]");
    TORCH_CHECK(bias.device().is_cpu() && bias.scalar_type() == at::kFloat &&
                bias.is_contiguous() && bias.dim() == 1 &&
                (bias.numel() == 0 || bias.numel() == channels),
                "bias must be empty or contiguous CPU FP32 [C]");
    TORCH_CHECK(states.device().is_cpu() && states.dim() == 3 &&
                states.size(1) == channels && states.size(2) == 3 &&
                states.stride(0) >= channels * 3 &&
                states.stride(1) == 3 && states.stride(2) == 1 &&
                (states.scalar_type() == at::kBFloat16 ||
                 states.scalar_type() == at::kFloat),
                "states must be CPU BF16/FP32 with interleaved [slots,C,3] layout");
    TORCH_CHECK(vector_mode == 0 || vector_mode == 1, "vector_mode must be 0 or 1");
#if !defined(__AVX512F__)
    TORCH_CHECK(vector_mode == 0, "AVX-512 is required for vector mode");
#endif
    auto slots = long_values(conv_state_indices);
    TORCH_CHECK(static_cast<int64_t>(slots.size()) == batch, "decode batch mismatch");
    for (int64_t n = 0; n < batch; ++n) {
        TORCH_CHECK(slots[n] >= 0 && slots[n] < states.size(0),
                    "invalid convolution slot");
        for (int64_t k = 0; k < n; ++k)
            TORCH_CHECK(slots[k] != slots[n], "duplicate convolution slot");
    }

    auto raw = at::empty({batch, channels}, x.options().dtype(at::kFloat));
    const BF16* x_data = x.data_ptr<BF16>();
    float* out_data = raw.data_ptr<float>();
    const float* weight = packed_weight.data_ptr<float>();
    const float* w0 = weight;
    const float* w1 = weight + channels;
    const float* w2 = weight + 2 * channels;
    const float* w3 = weight + 3 * channels;
    const float* bias_data = bias.numel() ? bias.data_ptr<float>() : nullptr;
    const auto input_batch_stride = x.stride(0);
    const auto state_slot_stride = states.stride(0);
    const bool bf16_state = states.scalar_type() == at::kBFloat16;
    BF16* state_bf16 = bf16_state ? states.data_ptr<BF16>() : nullptr;
    float* state_fp32 = bf16_state ? nullptr : states.data_ptr<float>();
    channel_grain = std::max<int64_t>(1, channel_grain);

    at::parallel_for(0, batch * channels, channel_grain, [&](int64_t begin, int64_t end) {
        int64_t i = begin;
        while (i < end) {
            const int64_t n = i / channels, c0 = i % channels;
            const int64_t count = std::min<int64_t>(end - i, channels - c0);
            const BF16* xin = x_data + n * input_batch_stride + c0;
            float* dst = out_data + n * channels + c0;
            int64_t j = 0;
            if (bf16_state) {
                BF16* state = state_bf16 + slots[n] * state_slot_stride + 3 * c0;
#if defined(__AVX512F__)
                if (vector_mode == 1) {
                    const __m512i index = _mm512_setr_epi32(
                        0, 3, 6, 9, 12, 15, 18, 21,
                        24, 27, 30, 33, 36, 39, 42, 45);
                    const __m512i one = _mm512_set1_epi32(1);
                    for (; j + 16 <= count; j += 16) {
                        BF16* p = state + 3 * j;
                        const __m512i v01 = _mm512_i32gather_epi32(index, p, 2);
                        const __m512i v12 = _mm512_i32gather_epi32(
                            _mm512_add_epi32(index, one), p, 2);
                        const __m256i xb = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(xin + j));
                        const __m512i xbits = _mm512_cvtepu16_epi32(xb);
                        __m512 value = _mm512_mul_ps(
                            bf16_low_to_fp32(v01), _mm512_loadu_ps(w0 + c0 + j));
                        value = _mm512_add_ps(value, _mm512_mul_ps(
                            bf16_high_to_fp32(v01), _mm512_loadu_ps(w1 + c0 + j)));
                        value = _mm512_add_ps(value, _mm512_mul_ps(
                            bf16_high_to_fp32(v12), _mm512_loadu_ps(w2 + c0 + j)));
                        value = _mm512_add_ps(value, _mm512_mul_ps(
                            _mm512_castsi512_ps(_mm512_slli_epi32(xbits, 16)),
                            _mm512_loadu_ps(w3 + c0 + j)));
                        if (bias_data)
                            value = _mm512_add_ps(value, _mm512_loadu_ps(bias_data + c0 + j));
                        _mm512_storeu_ps(dst + j, value);
                        // Store [old tap1, old tap2] and [old tap2, input] per channel.
                        const __m512i new01 = _mm512_or_si512(
                            _mm512_srli_epi32(v01, 16),
                            _mm512_and_si512(v12, _mm512_set1_epi32(static_cast<int>(0xffff0000u))));
                        const __m512i new12 = _mm512_or_si512(
                            _mm512_srli_epi32(v12, 16),
                            _mm512_slli_epi32(xbits, 16));
                        _mm512_i32scatter_epi32(p, index, new01, 2);
                        _mm512_i32scatter_epi32(
                            p, _mm512_add_epi32(index, one), new12, 2);
                    }
                }
#endif
                for (; j < count; ++j) {
                    BF16* p = state + 3 * j;
                    const float h0 = static_cast<float>(p[0]);
                    const float h1 = static_cast<float>(p[1]);
                    const float h2 = static_cast<float>(p[2]);
                    const BF16 current = xin[j];
                    float value = h0 * w0[c0 + j];
                    value += h1 * w1[c0 + j];
                    value += h2 * w2[c0 + j];
                    value += static_cast<float>(current) * w3[c0 + j];
                    dst[j] = bias_data ? value + bias_data[c0 + j] : value;
                    p[0] = p[1]; p[1] = p[2]; p[2] = current;
                }
            } else {
                float* state = state_fp32 + slots[n] * state_slot_stride + 3 * c0;
#if defined(__AVX512F__)
                if (vector_mode == 1) {
                    const __m512i index = _mm512_setr_epi32(
                        0, 3, 6, 9, 12, 15, 18, 21,
                        24, 27, 30, 33, 36, 39, 42, 45);
                    const __m512i one = _mm512_set1_epi32(1);
                    for (; j + 16 <= count; j += 16) {
                        float* p = state + 3 * j;
                        const __m512 h0 = _mm512_i32gather_ps(index, p, 4);
                        const __m512 h1 = _mm512_i32gather_ps(
                            _mm512_add_epi32(index, one), p, 4);
                        const __m512 h2 = _mm512_i32gather_ps(
                            _mm512_add_epi32(index, _mm512_set1_epi32(2)), p, 4);
                        const __m512 xf = load_bf16x16(xin + j);
                        __m512 value = _mm512_mul_ps(h0, _mm512_loadu_ps(w0 + c0 + j));
                        value = _mm512_add_ps(value, _mm512_mul_ps(
                            h1, _mm512_loadu_ps(w1 + c0 + j)));
                        value = _mm512_add_ps(value, _mm512_mul_ps(
                            h2, _mm512_loadu_ps(w2 + c0 + j)));
                        value = _mm512_add_ps(value, _mm512_mul_ps(
                            xf, _mm512_loadu_ps(w3 + c0 + j)));
                        if (bias_data)
                            value = _mm512_add_ps(value, _mm512_loadu_ps(bias_data + c0 + j));
                        _mm512_storeu_ps(dst + j, value);
                        _mm512_i32scatter_ps(p, index, h1, 4);
                        _mm512_i32scatter_ps(p, _mm512_add_epi32(index, one), h2, 4);
                        _mm512_i32scatter_ps(p, _mm512_add_epi32(
                            index, _mm512_set1_epi32(2)), xf, 4);
                    }
                }
#endif
                for (; j < count; ++j) {
                    float* p = state + 3 * j;
                    const float h0 = p[0], h1 = p[1], h2 = p[2];
                    const float current = static_cast<float>(xin[j]);
                    float value = h0 * w0[c0 + j];
                    value += h1 * w1[c0 + j];
                    value += h2 * w2[c0 + j];
                    value += current * w3[c0 + j];
                    dst[j] = bias_data ? value + bias_data[c0 + j] : value;
                    p[0] = h1; p[1] = h2; p[2] = current;
                }
            }
            i += count;
        }
    });
    at::silu_(raw);
    return raw.to(at::kBFloat16);
}
}  // namespace

TORCH_LIBRARY(kda_short_conv_v5, m) {
    m.def("decode(Tensor x, Tensor weight_packed, Tensor bias, Tensor states, Tensor indices, int channel_grain, int vector_mode) -> Tensor");
}
TORCH_LIBRARY_IMPL(kda_short_conv_v5, CPU, m) {
    m.impl("decode", decode);
}
