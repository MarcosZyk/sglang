
#include <ATen/ATen.h>
#include <torch/all.h>
#include <torch/library.h>
#include <array>
#include <cstring>
#include <chrono>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

at::Tensor fused_experts_cpu(
    at::Tensor& hidden_states, at::Tensor& w1, at::Tensor& w2,
    at::Tensor& topk_weights, at::Tensor& topk_ids, bool inplace,
    int64_t moe_comp_method, const std::optional<at::Tensor>& w1_scale,
    const std::optional<at::Tensor>& w2_scale, const std::optional<at::Tensor>& w1_zero,
    const std::optional<at::Tensor>& w2_zero,
    const std::optional<std::vector<int64_t>> block_size,
    const std::optional<at::Tensor>& w1_bias, const std::optional<at::Tensor>& w2_bias,
    const std::optional<double>& alpha, const std::optional<double>& limit,
    bool is_vnni, const std::optional<std::string>& activation);

extern thread_local std::array<double, 8> moe_profile_times;

std::tuple<at::Tensor, at::Tensor> fused_experts_cpu_profile(
    at::Tensor& hidden_states, at::Tensor& w1, at::Tensor& w2,
    at::Tensor& topk_weights, at::Tensor& topk_ids, bool inplace,
    int64_t moe_comp_method, const std::optional<at::Tensor>& w1_scale,
    const std::optional<at::Tensor>& w2_scale, const std::optional<at::Tensor>& w1_zero,
    const std::optional<at::Tensor>& w2_zero,
    const std::optional<std::vector<int64_t>> block_size,
    const std::optional<at::Tensor>& w1_bias, const std::optional<at::Tensor>& w2_bias,
    const std::optional<double>& alpha, const std::optional<double>& limit,
    bool is_vnni, const std::optional<std::string>& activation) {
  const auto cpp_start = std::chrono::steady_clock::now();
  at::Tensor out = fused_experts_cpu(
      hidden_states, w1, w2, topk_weights, topk_ids, inplace, moe_comp_method,
      w1_scale, w2_scale, w1_zero, w2_zero, block_size, w1_bias, w2_bias,
      alpha, limit, is_vnni, activation);
  const auto cpp_end = std::chrono::steady_clock::now();
  auto times = at::empty({9}, at::TensorOptions().dtype(at::kDouble).device(at::kCPU));
  std::memcpy(times.data_ptr<double>(), moe_profile_times.data(), 8 * sizeof(double));
  times.data_ptr<double>()[8] = std::chrono::duration<double, std::milli>(cpp_end - cpp_start).count();
  return {out, times};
}

TORCH_LIBRARY(sgl_moe_phase, m) {
  m.def(
      "fused_experts_cpu(Tensor hidden_states, Tensor w1, Tensor w2, Tensor topk_weights, Tensor topk_ids, bool "
      "inplace, int moe_comp_method, Tensor? w1_scale, Tensor? w2_scale, "
      "Tensor? w1_zero, Tensor? w2_zero, int[]? block_size, Tensor? w1_bias, Tensor? w2_bias, float? alpha, float? "
      "limit, bool is_vnni, str? activation=None) -> (Tensor, Tensor)");
  m.impl("fused_experts_cpu", torch::kCPU, &fused_experts_cpu_profile);
}
