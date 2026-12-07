"""Build a cache-chunk-tunable MoE clone with the same workspace phase clocks."""
from pathlib import Path
import shutil

import torch
from torch.utils.cpp_extension import load

CPU = Path("/opt/.venv/lib/python3.12/site-packages/sglang/kernels/aot/csrc/cpu")
AOT = CPU.parents[1]
OUT = Path("/workspace/.cache/moe_chunk_tune_20261129")
SRC = OUT / "src"
SRC.mkdir(parents=True, exist_ok=True)

FILES = [
    "moe.cpp", "moe_fp8.cpp", "moe_int8.cpp", "moe_int4.cpp",
    "gemm.cpp", "gemm_fp8.cpp", "gemm_int8.cpp", "gemm_int4.cpp",
]
for name in FILES:
    shutil.copy2(CPU / name, SRC / name)


def once(s: str, old: str, new: str) -> str:
    n = s.count(old)
    if n != 1:
        raise RuntimeError(f"Expected exactly one occurrence, found {n}: {old[:100]!r}")
    return s.replace(old, new)


p = SRC / "moe.cpp"
s = p.read_text()
s = once(
    s,
    '#include "gemm.h"\n',
    '#include "gemm.h"\n#include <array>\n#include <chrono>\n#include <cstring>\n\n'
    'using MoeProfileClock = std::chrono::steady_clock;\n'
    'thread_local std::array<double, 8> moe_profile_times{};\n'
    'static double moe_elapsed_ms(MoeProfileClock::time_point a, MoeProfileClock::time_point b) {\n'
    '  return std::chrono::duration<double, std::milli>(b - a).count();\n'
    '}\n'
)
a = s.index("void fused_experts_kernel_impl(")
b = s.index("template <typename scalar_t>\nvoid shared_expert_kernel_impl(", a)
seg = s[a:b]
seg = once(
    seg,
    "  // here we only parallel on half of 2N to fuse silu_and_mul with gemm\n",
    "  const auto prof_gemm1_start = MoeProfileClock::now();\n"
    "  // here we only parallel on half of 2N to fuse silu_and_mul with gemm\n",
)
seg = once(
    seg,
    "  // stage 2: intermediate_cache2 = intermediate_cache1 @ w2\n",
    "  moe_profile_times[3] = moe_elapsed_ms(prof_gemm1_start, MoeProfileClock::now());\n"
    "  // stage 2: intermediate_cache2 = intermediate_cache1 @ w2\n",
)
seg = once(
    seg,
    "  // parallel on [MB2, NB2]\n",
    "  const auto prof_gemm2_start = MoeProfileClock::now();\n"
    "  // parallel on [MB2, NB2]\n",
)
seg = once(
    seg,
    "  // stage 3: out = intermediate_cache2.sum(dim=1)\n",
    "  moe_profile_times[4] = moe_elapsed_ms(prof_gemm2_start, MoeProfileClock::now());\n"
    "  const auto prof_reduce_start = MoeProfileClock::now();\n"
    "  // stage 3: out = intermediate_cache2.sum(dim=1)\n",
)
tail = "  });\n}\n\n"
if not seg.endswith(tail):
    raise RuntimeError("Unexpected fused_experts_kernel_impl ending")
seg = seg[:-len(tail)] + (
    "  });\n"
    "  moe_profile_times[5] = moe_elapsed_ms(prof_reduce_start, MoeProfileClock::now());\n"
    "}\n\n"
)
s = s[:a] + seg + s[b:]
a = s.index("at::Tensor fused_experts_cpu(")
b = s.index("// shared expert kernel", a)
seg = s[a:b]
seg = once(
    seg,
    "    const std::optional<std::string>& activation) {\n",
    "    const std::optional<std::string>& activation) {\n"
    "  const auto prof_start = MoeProfileClock::now();\n"
    "  moe_profile_times.fill(0.0);\n",
)
seg = once(
    seg,
    "  int64_t num_tokens_post_pad = moe_align_block_size<BLOCK_M>(\n",
    "  const auto prof_sort_start = MoeProfileClock::now();\n"
    "  int64_t num_tokens_post_pad = moe_align_block_size<BLOCK_M>(\n",
)
seg = once(
    seg,
    "  // unlike triton kernel, we fuse silu with gemm1 so only need 2 intermediate_caches:\n",
    "  const auto prof_sort_end = MoeProfileClock::now();\n"
    "  // unlike triton kernel, we fuse silu with gemm1 so only need 2 intermediate_caches:\n",
)
seg = once(
    seg,
    '  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "fused_experts_kernel_impl", [&] {\n',
    '  const auto prof_compute_start = MoeProfileClock::now();\n'
    '  AT_DISPATCH_REDUCED_FLOATING_TYPES(st, "fused_experts_kernel_impl", [&] {\n',
)
seg = once(
    seg,
    "  return out_hidden_states;\n",
    "  const auto prof_end = MoeProfileClock::now();\n"
    "  moe_profile_times[0] = moe_elapsed_ms(prof_start, prof_sort_start);\n"
    "  moe_profile_times[1] = moe_elapsed_ms(prof_sort_start, prof_sort_end);\n"
    "  moe_profile_times[2] = moe_elapsed_ms(prof_sort_end, prof_compute_start);\n"
    "  moe_profile_times[7] = moe_elapsed_ms(prof_start, prof_end);\n"
    "  moe_profile_times[6] = moe_profile_times[7] - (moe_profile_times[0] + moe_profile_times[1] + "
    "moe_profile_times[2] + moe_profile_times[3] + moe_profile_times[4] + moe_profile_times[5]);\n"
    "  return out_hidden_states;\n",
)
s = s[:a] + seg + s[b:]
# Keep A and B in the same compiled translation unit; only scratch ownership differs.
s = once(s, "at::Tensor fused_experts_cpu(", "at::Tensor fused_experts_cpu_breakdown(")
s = once(
    s,
    "    const std::optional<std::string>& activation) {\n  const auto prof_start",
    "    const std::optional<std::string>& activation,\n"
    "    at::Tensor& workspace_ids, at::Tensor& workspace_data,\n"
    "    bool reuse_workspace) {\n  const auto prof_start",
)
s = once(
    s,
    '''  auto buffer = at::empty(
      {max_num_tokens_padded + max_num_blocks + (num_threads + 1) * E + (E + 1) + (max_num_blocks + 1)},
      topk_ids_.options());''',
    '''  const int64_t required_ids = max_num_tokens_padded + max_num_blocks +
      (num_threads + 1) * E + (E + 1) + (max_num_blocks + 1);
  at::Tensor buffer;
  if (reuse_workspace) {
    TORCH_CHECK(workspace_ids.device().is_cpu() && workspace_ids.scalar_type() == at::kInt &&
        workspace_ids.is_contiguous() && workspace_ids.numel() >= required_ids,
        "MoE index workspace is invalid or too small: need ", required_ids);
    buffer = workspace_ids;
  } else {
    buffer = at::empty({required_ids}, topk_ids_.options());
  }''',
)
s = once(
    s,
    '  auto buffer2 = at::empty({buffer_size_nbytes}, hidden_states.options().dtype(at::kChar));',
    '''  at::Tensor buffer2;
  if (reuse_workspace) {
    TORCH_CHECK(workspace_data.device().is_cpu() && workspace_data.scalar_type() == at::kChar &&
        workspace_data.is_contiguous() && workspace_data.numel() >= buffer_size_nbytes,
        "MoE data workspace is invalid or too small: need ", buffer_size_nbytes);
    buffer2 = workspace_data;
  } else {
    buffer2 = at::empty({buffer_size_nbytes}, hidden_states.options().dtype(at::kChar));
  }''',
)
# Tune only the two BF16 routed-expert N-block loops. A zero value keeps
# SGLang's original get_cache_blocks() decision exactly.
s = once(s, "fused_experts_cpu_breakdown(", "fused_experts_cpu_chunk_tune(")
s = once(
    s,
    '''#include "gemm.h"
''',
    '''#include "gemm.h"

template <typename T, typename func_t>
inline void loop_2d_tuned(int64_t mb0, int64_t mb1, int64_t nb0, int64_t nb1,
                          int64_t chunk_size, int64_t cache_blocks_nb, const func_t& f) {
  if (cache_blocks_nb == 0) {
    loop_2d<T>(mb0, mb1, nb0, nb1, chunk_size, f);
    return;
  }
  for (int64_t nbb = nb0; nbb < nb1; nbb += cache_blocks_nb) {
    for (int64_t mb = mb0; mb < mb1; ++mb) {
      for (int64_t nb = nbb; nb < std::min(nbb + cache_blocks_nb, nb1); ++nb) {
        f(mb, nb, nb - nbb);
      }
    }
  }
}
''',
)
a = s.index("void fused_experts_kernel_impl(")
b = s.index("template <typename scalar_t>\nvoid shared_expert_kernel_impl(", a)
seg = s[a:b]
seg = once(seg, "    bool with_bias) {",
           "    bool with_bias,\n    int64_t stage1_blocks,\n    int64_t stage2_blocks) {")
seg = once(seg, "loop_2d<scalar_t>(mb0, mb1, nb0, nb1, BLOCK_N * K * 2,",
           "loop_2d_tuned<scalar_t>(mb0, mb1, nb0, nb1, BLOCK_N * K * 2, stage1_blocks,")
seg = once(seg, "loop_2d<scalar_t>(mb0, mb1, nb0, nb1, BLOCK_N * IC,",
           "loop_2d_tuned<scalar_t>(mb0, mb1, nb0, nb1, BLOCK_N * IC, stage2_blocks,")
s = s[:a] + seg + s[b:]
a = s.index("at::Tensor fused_experts_cpu_chunk_tune(")
b = s.index("// shared expert kernel", a)
seg = s[a:b]
seg = once(seg, "    bool reuse_workspace) {",
           "    bool reuse_workspace,\n    int64_t stage1_blocks,\n    int64_t stage2_blocks) {")
seg = once(seg, "  const auto prof_start = MoeProfileClock::now();\n",
           "  const auto prof_start = MoeProfileClock::now();\n"
           "  TORCH_CHECK(stage1_blocks >= 0 && stage1_blocks <= 256 &&\n"
           "              stage2_blocks >= 0 && stage2_blocks <= 256,\n"
           "              \"Invalid MoE cache block count\");\n")
seg = once(
    seg,
    '''          act_func,
          with_bias);
    }
  });''',
    '''          act_func,
          with_bias,
          stage1_blocks,
          stage2_blocks);
    }
  });''',
)
s = s[:a] + seg + s[b:]
p.write_text(s)

registration = r'''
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
'''
registration = once(registration, "at::Tensor fused_experts_cpu(", "at::Tensor fused_experts_cpu_breakdown(")
registration = once(
    registration,
    "bool is_vnni, const std::optional<std::string>& activation);",
    "bool is_vnni, const std::optional<std::string>& activation,\n"
    "    at::Tensor& workspace_ids, at::Tensor& workspace_data, bool reuse_workspace);",
)
registration = once(
    registration,
    "bool is_vnni, const std::optional<std::string>& activation) {",
    "bool is_vnni, const std::optional<std::string>& activation,\n"
    "    at::Tensor& workspace_ids, at::Tensor& workspace_data, bool reuse_workspace) {",
)
registration = once(registration, "at::Tensor out = fused_experts_cpu(",
                    "at::Tensor out = fused_experts_cpu_breakdown(")
registration = once(registration, "alpha, limit, is_vnni, activation);",
                    "alpha, limit, is_vnni, activation, workspace_ids, workspace_data, reuse_workspace);")
registration = once(
    registration,
    '"limit, bool is_vnni, str? activation=None) -> (Tensor, Tensor)"',
    '"limit, bool is_vnni, str? activation, Tensor workspace_ids, Tensor workspace_data, bool reuse_workspace) -> (Tensor, Tensor)"',
)
registration = once(registration, "TORCH_LIBRARY(sgl_moe_phase, m)",
                    "TORCH_LIBRARY(sgl_moe_workspace_breakdown, m)")
registration = once(registration, "at::Tensor fused_experts_cpu_breakdown(", "at::Tensor fused_experts_cpu_chunk_tune(")
registration = once(registration, "at::Tensor out = fused_experts_cpu_breakdown(",
                    "at::Tensor out = fused_experts_cpu_chunk_tune(")
registration = once(
    registration,
    "at::Tensor& workspace_ids, at::Tensor& workspace_data, bool reuse_workspace);",
    "at::Tensor& workspace_ids, at::Tensor& workspace_data, bool reuse_workspace,\n"
    "    int64_t stage1_blocks, int64_t stage2_blocks);",
)
registration = once(
    registration,
    "at::Tensor& workspace_ids, at::Tensor& workspace_data, bool reuse_workspace) {",
    "at::Tensor& workspace_ids, at::Tensor& workspace_data, bool reuse_workspace,\n"
    "    int64_t stage1_blocks, int64_t stage2_blocks) {",
)
registration = once(
    registration,
    "alpha, limit, is_vnni, activation, workspace_ids, workspace_data, reuse_workspace);",
    "alpha, limit, is_vnni, activation, workspace_ids, workspace_data, reuse_workspace,\n"
    "      stage1_blocks, stage2_blocks);",
)
registration = once(
    registration,
    '"limit, bool is_vnni, str? activation, Tensor workspace_ids, Tensor workspace_data, bool reuse_workspace) -> (Tensor, Tensor)"',
    '"limit, bool is_vnni, str? activation, Tensor workspace_ids, Tensor workspace_data, bool reuse_workspace, int stage1_blocks, int stage2_blocks) -> (Tensor, Tensor)"',
)
registration = once(registration, "TORCH_LIBRARY(sgl_moe_workspace_breakdown, m)",
                    "TORCH_LIBRARY(sgl_moe_chunk_tune, m)")
(SRC / "profile_extension.cpp").write_text(registration)

sources = [str(SRC / name) for name in FILES] + [str(SRC / "profile_extension.cpp")]
print("Compiling", len(sources), "sources", flush=True)
(OUT / "build").mkdir(parents=True, exist_ok=True)
lib = load(
    name="sgl_moe_chunk_tune_20261129",
    sources=sources,
    extra_include_paths=[str(CPU), str(AOT / "csrc"), str(AOT / "include")],
    extra_cflags=[
        "-O3", "-std=c++20", "-march=x86-64-v4", "-mavx512bf16",
        "-mavx512vnni", "-mamx-tile", "-mamx-bf16", "-mamx-int8",
        "-fopenmp", "-DSGLANG_CPU_FP8_CVT_FTZ",
    ],
    extra_ldflags=["-fopenmp"],
    build_directory=str(OUT / "build"),
    is_python_module=False,
    verbose=True,
)
print("BUILT_LIBRARY", lib, flush=True)
