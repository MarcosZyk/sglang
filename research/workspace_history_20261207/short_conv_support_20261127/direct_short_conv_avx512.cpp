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
#if defined(__AVX512F__)
inline __m512 load_bf16x16(const BF16* src) {
    const __m256i bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bits), 16));
}
#endif

std::vector<int64_t> long_values(const at::Tensor& x) {
    auto y = x.to(at::kLong).contiguous();
    const auto* ptr = y.data_ptr<int64_t>();
    return std::vector<int64_t>(ptr, ptr + y.numel());
}

void check_common(const at::Tensor& packed_weight, const at::Tensor& bias,
                  const at::Tensor& states, int64_t channels) {
    TORCH_CHECK(packed_weight.device().is_cpu() && packed_weight.scalar_type() == at::kFloat &&
                packed_weight.dim() == 2 && packed_weight.is_contiguous(),
                "packed weights must be contiguous CPU FP32 [W,C]");
    TORCH_CHECK(packed_weight.size(1) == channels && packed_weight.size(0) >= 2,
                "packed weight shape mismatch");
    TORCH_CHECK(states.device().is_cpu() && states.dim() == 3 &&
                states.size(1) == channels &&
                states.size(2) == packed_weight.size(0) - 1 &&
                (states.scalar_type() == at::kBFloat16 || states.scalar_type() == at::kFloat),
                "states must be CPU BF16/FP32 [slots,C,W-1]");
    TORCH_CHECK(bias.device().is_cpu() && bias.scalar_type() == at::kFloat &&
                bias.is_contiguous() && bias.dim() == 1 &&
                (bias.numel() == 0 || bias.numel() == channels),
                "bias must be empty or contiguous CPU FP32 [C]");
}

std::vector<float> capture_history(const at::Tensor& states,
                                   const std::vector<int64_t>& slots,
                                   const std::vector<uint8_t>& initial,
                                   int64_t channels, int64_t history_len) {
    const int64_t batch = slots.size();
    const auto s0 = states.stride(0), s1 = states.stride(1), s2 = states.stride(2);
    std::vector<float> history(batch * history_len * channels, 0.0f);
    const bool bf16 = states.scalar_type() == at::kBFloat16;
    const BF16* bs = bf16 ? states.data_ptr<BF16>() : nullptr;
    const float* fs = bf16 ? nullptr : states.data_ptr<float>();
    for (int64_t n = 0; n < batch; ++n) {
        TORCH_CHECK(slots[n] >= 0 && slots[n] < states.size(0), "invalid convolution slot");
        if (!initial[n]) continue;
        for (int64_t j = 0; j < history_len; ++j) {
            float* dst = history.data() + (n * history_len + j) * channels;
            for (int64_t c = 0; c < channels; ++c) {
                const int64_t off = slots[n] * s0 + c * s1 + j * s2;
                dst[c] = bf16 ? static_cast<float>(bs[off]) : fs[off];
            }
        }
    }
    return history;
}

void store_states(const at::Tensor& states, const std::vector<int64_t>& slots,
                  const std::vector<int64_t>& starts,
                  const std::vector<float>& history,
                  const BF16* x_data, int64_t channels, int64_t history_len,
                  int64_t token_stride) {
    const bool bf16 = states.scalar_type() == at::kBFloat16;
    BF16* bs = bf16 ? states.data_ptr<BF16>() : nullptr;
    float* fs = bf16 ? nullptr : states.data_ptr<float>();
    const auto s0 = states.stride(0), s1 = states.stride(1), s2 = states.stride(2);
    for (int64_t n = 0; n < static_cast<int64_t>(slots.size()); ++n) {
        const int64_t length = starts[n + 1] - starts[n];
        for (int64_t j = 0; j < history_len; ++j) {
            const int64_t src = length - history_len + j;
            for (int64_t c = 0; c < channels; ++c) {
                const float value = src >= 0
                    ? static_cast<float>(x_data[(starts[n] + src) * token_stride + c])
                    : history[(n * history_len + history_len + src) * channels + c];
                const int64_t off = slots[n] * s0 + c * s1 + j * s2;
                if (bf16) bs[off] = BF16(value);
                else fs[off] = value;
            }
        }
    }
}

at::Tensor prefill_blocked(const at::Tensor& x, const at::Tensor& packed_weight,
                   const at::Tensor& bias, const at::Tensor& states,
                   const at::Tensor& has_initial_state,
                   const at::Tensor& cache_indices,
                   const at::Tensor& query_start_loc, int64_t token_grain,
                           int64_t channel_tile) {
    TORCH_CHECK(x.device().is_cpu() && x.scalar_type() == at::kBFloat16 &&
                x.dim() == 2 && x.stride(0) == 1 && x.stride(1) >= x.size(0),
                "x must be CPU BF16 channel-contiguous [C,T] with token stride >= C");
    const int64_t channels = x.size(0), tokens = x.size(1);
    const int64_t input_token_stride = x.stride(1);
    check_common(packed_weight, bias, states, channels);
    const int64_t width = packed_weight.size(0), history_len = width - 1;
    auto slots = long_values(cache_indices);
    auto starts = long_values(query_start_loc);
    auto flags = has_initial_state.to(at::kBool).contiguous();
    TORCH_CHECK(static_cast<int64_t>(starts.size()) == static_cast<int64_t>(slots.size()) + 1 &&
                flags.numel() == static_cast<int64_t>(slots.size()) &&
                starts.front() == 0 && starts.back() == tokens, "sequence metadata mismatch");
    const auto* flag_data = flags.data_ptr<bool>();
    std::vector<uint8_t> initial(flag_data, flag_data + flags.numel());
    for (int64_t n = 0; n < static_cast<int64_t>(slots.size()); ++n) {
        TORCH_CHECK(starts[n + 1] > starts[n], "empty sequence unsupported");
        for (int64_t k = 0; k < n; ++k)
            TORCH_CHECK(slots[k] != slots[n], "duplicate convolution slot");
    }
    auto history = capture_history(states, slots, initial, channels, history_len);
    std::vector<int32_t> token_sequence(tokens);
    for (int64_t n = 0; n < static_cast<int64_t>(slots.size()); ++n)
        std::fill(token_sequence.begin() + starts[n],
                  token_sequence.begin() + starts[n + 1], static_cast<int32_t>(n));
    auto raw = at::empty({tokens, channels}, x.options().dtype(at::kFloat));
    const BF16* x_data = x.data_ptr<BF16>();
    float* out_data = raw.data_ptr<float>();
    const float* w_data = packed_weight.data_ptr<float>();
    const float* bias_data = bias.numel() ? bias.data_ptr<float>() : nullptr;
    token_grain = std::max<int64_t>(1, token_grain);
    channel_tile = std::max<int64_t>(1, std::min<int64_t>(channel_tile, channels));
    at::parallel_for(0, tokens, token_grain, [&](int64_t begin, int64_t end) {
        for (int64_t c0 = 0; c0 < channels; c0 += channel_tile) {
            const int64_t cend = std::min<int64_t>(channels, c0 + channel_tile);
            for (int64_t t = begin; t < end; ++t) {
                const int64_t n = token_sequence[t];
                const int64_t position = t - starts[n];
                float* dst = out_data + t * channels;
                if (width == 4 && position >= 3) {
                    const BF16* x0 = x_data + (t - 3) * input_token_stride;
                    const BF16* x1 = x_data + (t - 2) * input_token_stride;
                    const BF16* x2 = x_data + (t - 1) * input_token_stride;
                    const BF16* x3 = x_data + t * input_token_stride;
                    const float* w0 = w_data;
                    const float* w1 = w_data + channels;
                    const float* w2 = w_data + 2 * channels;
                    const float* w3 = w_data + 3 * channels;
                    int64_t c = c0;
#if defined(__AVX512F__)
                for (; c + 16 <= cend; c += 16) {
                    __m512 value = _mm512_mul_ps(load_bf16x16(x0 + c), _mm512_loadu_ps(w0 + c));
                    value = _mm512_add_ps(value, _mm512_mul_ps(load_bf16x16(x1 + c), _mm512_loadu_ps(w1 + c)));
                    value = _mm512_add_ps(value, _mm512_mul_ps(load_bf16x16(x2 + c), _mm512_loadu_ps(w2 + c)));
                    value = _mm512_add_ps(value, _mm512_mul_ps(load_bf16x16(x3 + c), _mm512_loadu_ps(w3 + c)));
                    if (bias_data) value = _mm512_add_ps(value, _mm512_loadu_ps(bias_data + c));
                    _mm512_storeu_ps(dst + c, value);
                }
#endif
                for (; c < cend; ++c) {
                        float value = static_cast<float>(x0[c]) * w0[c];
                        value += static_cast<float>(x1[c]) * w1[c];
                        value += static_cast<float>(x2[c]) * w2[c];
                        value += static_cast<float>(x3[c]) * w3[c];
                        dst[c] = bias_data ? value + bias_data[c] : value;
                    }
                } else {
                    for (int64_t c = c0; c < cend; ++c) {
                        float value = 0.0f;
                        for (int64_t j = 0; j < width; ++j) {
                            const int64_t src = position - history_len + j;
                            const float input = src >= 0
                                ? static_cast<float>(x_data[(starts[n] + src) * input_token_stride + c])
                                : history[(n * history_len + history_len + src) * channels + c];
                            value += input * w_data[j * channels + c];
                        }
                        dst[c] = bias_data ? value + bias_data[c] : value;
                    }
                }
            }
        }
    });
    store_states(states, slots, starts, history, x_data, channels, history_len,
                 input_token_stride);
    at::silu_(raw);
    return raw.to(at::kBFloat16).transpose(0, 1);
}

at::Tensor decode(const at::Tensor& x, const at::Tensor& packed_weight,
                  const at::Tensor& bias, const at::Tensor& states,
                  const at::Tensor& conv_state_indices, int64_t channel_grain) {
    TORCH_CHECK(x.device().is_cpu() && x.scalar_type() == at::kBFloat16 &&
                x.dim() == 2 && x.stride(1) == 1 && x.stride(0) >= x.size(1),
                "x must be channel-contiguous CPU BF16 [B,C] with row stride >= C");
    const int64_t batch = x.size(0), channels = x.size(1);
    const int64_t input_batch_stride = x.stride(0);
    check_common(packed_weight, bias, states, channels);
    const int64_t width = packed_weight.size(0), history_len = width - 1;
    auto slots = long_values(conv_state_indices);
    TORCH_CHECK(static_cast<int64_t>(slots.size()) == batch, "decode batch mismatch");
    for (int64_t n = 0; n < batch; ++n)
        for (int64_t k = 0; k < n; ++k)
            TORCH_CHECK(slots[k] != slots[n], "duplicate convolution slot");
#if defined(__AVX512F__)
    if (width == 4 && states.stride(1) == 1) {
        for (int64_t n = 0; n < batch; ++n)
            TORCH_CHECK(slots[n] >= 0 && slots[n] < states.size(0), "invalid convolution slot");
        auto raw = at::empty({batch, channels}, x.options().dtype(at::kFloat));
        const BF16* x_data = x.data_ptr<BF16>();
        float* out_data = raw.data_ptr<float>();
        const float* w_data = packed_weight.data_ptr<float>();
        const float* bias_data = bias.numel() ? bias.data_ptr<float>() : nullptr;
        const float* w0 = w_data;
        const float* w1 = w_data + channels;
        const float* w2 = w_data + 2 * channels;
        const float* w3 = w_data + 3 * channels;
        const auto state_slot_stride = states.stride(0);
        const auto state_tap_stride = states.stride(2);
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
                const int64_t offset = slots[n] * state_slot_stride + c0;
                int64_t j = 0;
                if (bf16_state) {
                    BF16* p0 = state_bf16 + offset;
                    BF16* p1 = p0 + state_tap_stride;
                    BF16* p2 = p1 + state_tap_stride;
                    for (; j + 16 <= count; j += 16) {
                        const __m256i h1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + j));
                        const __m256i h2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + j));
                        const __m256i xb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xin + j));
                        __m512 value = _mm512_mul_ps(load_bf16x16(p0 + j), _mm512_loadu_ps(w0 + c0 + j));
                        value = _mm512_add_ps(value, _mm512_mul_ps(load_bf16x16(p1 + j), _mm512_loadu_ps(w1 + c0 + j)));
                        value = _mm512_add_ps(value, _mm512_mul_ps(load_bf16x16(p2 + j), _mm512_loadu_ps(w2 + c0 + j)));
                        value = _mm512_add_ps(value, _mm512_mul_ps(load_bf16x16(xin + j), _mm512_loadu_ps(w3 + c0 + j)));
                        if (bias_data) value = _mm512_add_ps(value, _mm512_loadu_ps(bias_data + c0 + j));
                        _mm512_storeu_ps(dst + j, value);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + j), h1);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + j), h2);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + j), xb);
                    }
                    for (; j < count; ++j) {
                        float value = static_cast<float>(p0[j]) * w0[c0 + j];
                        value += static_cast<float>(p1[j]) * w1[c0 + j];
                        value += static_cast<float>(p2[j]) * w2[c0 + j];
                        value += static_cast<float>(xin[j]) * w3[c0 + j];
                        dst[j] = bias_data ? value + bias_data[c0 + j] : value;
                        const BF16 h1 = p1[j], h2 = p2[j], current = xin[j];
                        p0[j] = h1; p1[j] = h2; p2[j] = current;
                    }
                } else {
                    float* p0 = state_fp32 + offset;
                    float* p1 = p0 + state_tap_stride;
                    float* p2 = p1 + state_tap_stride;
                    for (; j + 16 <= count; j += 16) {
                        const __m512 h1 = _mm512_loadu_ps(p1 + j);
                        const __m512 h2 = _mm512_loadu_ps(p2 + j);
                        const __m512 xf = load_bf16x16(xin + j);
                        __m512 value = _mm512_mul_ps(_mm512_loadu_ps(p0 + j), _mm512_loadu_ps(w0 + c0 + j));
                        value = _mm512_add_ps(value, _mm512_mul_ps(h1, _mm512_loadu_ps(w1 + c0 + j)));
                        value = _mm512_add_ps(value, _mm512_mul_ps(h2, _mm512_loadu_ps(w2 + c0 + j)));
                        value = _mm512_add_ps(value, _mm512_mul_ps(xf, _mm512_loadu_ps(w3 + c0 + j)));
                        if (bias_data) value = _mm512_add_ps(value, _mm512_loadu_ps(bias_data + c0 + j));
                        _mm512_storeu_ps(dst + j, value);
                        _mm512_storeu_ps(p0 + j, h1);
                        _mm512_storeu_ps(p1 + j, h2);
                        _mm512_storeu_ps(p2 + j, xf);
                    }
                    for (; j < count; ++j) {
                        float value = p0[j] * w0[c0 + j];
                        value += p1[j] * w1[c0 + j];
                        value += p2[j] * w2[c0 + j];
                        const float current = static_cast<float>(xin[j]);
                        value += current * w3[c0 + j];
                        dst[j] = bias_data ? value + bias_data[c0 + j] : value;
                        const float h1 = p1[j], h2 = p2[j];
                        p0[j] = h1; p1[j] = h2; p2[j] = current;
                    }
                }
                i += count;
            }
        });
        at::silu_(raw);
        return raw.to(at::kBFloat16);
    }
#endif
    std::vector<uint8_t> initial(batch, 1);
    auto history = capture_history(states, slots, initial, channels, history_len);
    auto raw = at::empty({batch, channels}, x.options().dtype(at::kFloat));
    const BF16* x_data = x.data_ptr<BF16>();
    float* out_data = raw.data_ptr<float>();
    const float* w_data = packed_weight.data_ptr<float>();
    const float* bias_data = bias.numel() ? bias.data_ptr<float>() : nullptr;
    channel_grain = std::max<int64_t>(1, channel_grain);
    at::parallel_for(0, batch * channels, channel_grain, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            const int64_t n = i / channels, c = i % channels;
            float value = 0.0f;
            for (int64_t j = 0; j < history_len; ++j)
                value += history[(n * history_len + j) * channels + c]
                       * w_data[j * channels + c];
            value += static_cast<float>(x_data[n * input_batch_stride + c])
                     * w_data[history_len * channels + c];
            out_data[i] = bias_data ? value + bias_data[c] : value;
        }
    });
    for (int64_t n = 0; n < batch; ++n) {
        const int64_t slot = slots[n];
        const auto s0 = states.stride(0), s1 = states.stride(1), s2 = states.stride(2);
        if (states.scalar_type() == at::kBFloat16) {
            BF16* state_data = states.data_ptr<BF16>();
            for (int64_t j = 0; j < history_len; ++j)
                for (int64_t c = 0; c < channels; ++c) {
                    const float value = j + 1 < history_len
                        ? history[(n * history_len + j + 1) * channels + c]
                        : static_cast<float>(x_data[n * input_batch_stride + c]);
                    state_data[slot * s0 + c * s1 + j * s2] = BF16(value);
                }
        } else {
            float* state_data = states.data_ptr<float>();
            for (int64_t j = 0; j < history_len; ++j)
                for (int64_t c = 0; c < channels; ++c) {
                    const float value = j + 1 < history_len
                        ? history[(n * history_len + j + 1) * channels + c]
                        : static_cast<float>(x_data[n * input_batch_stride + c]);
                    state_data[slot * s0 + c * s1 + j * s2] = value;
                }
        }
    }
    at::silu_(raw);
    return raw.to(at::kBFloat16);
}
} // namespace

TORCH_LIBRARY(kda_short_conv_v3, m) {
    m.def("prefill(Tensor x, Tensor weight_packed, Tensor bias, Tensor states, Tensor initial, Tensor indices, Tensor starts, int token_grain, int channel_tile) -> Tensor");
    m.def("decode(Tensor x, Tensor weight_packed, Tensor bias, Tensor states, Tensor indices, int channel_grain) -> Tensor");
}
TORCH_LIBRARY_IMPL(kda_short_conv_v3, CPU, m) {
    m.impl("prefill", prefill_blocked);
    m.impl("decode", decode);
}
