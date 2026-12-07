assert __import__("pathlib").Path("/.dockerenv").exists()
"""Build an isolated SGLang CPU MoE op that accepts caller-owned scratch buffers."""
from pathlib import Path
import shutil

import torch
from torch.utils.cpp_extension import load

CPU = Path("/opt/.venv/lib/python3.12/site-packages/sglang/kernels/aot/csrc/cpu")
AOT = CPU.parents[1]
OUT = Path(__file__).resolve().parent.parent / "build/native/sgl_moe_workspace_20261129"
SRC = OUT / "src"
BUILD = OUT
SRC.mkdir(parents=True, exist_ok=True)
BUILD.mkdir(parents=True, exist_ok=True)
FILES = [
    "moe.cpp", "moe_fp8.cpp", "moe_int8.cpp", "moe_int4.cpp",
    "gemm.cpp", "gemm_fp8.cpp", "gemm_int8.cpp", "gemm_int4.cpp",
]
for name in FILES:
    shutil.copy2(CPU / name, SRC / name)


def once(s: str, old: str, new: str) -> str:
    n = s.count(old)
    if n != 1:
        raise RuntimeError(f"Expected one occurrence, got {n}: {old[:90]!r}")
    return s.replace(old, new)


p = SRC / "moe.cpp"
s = p.read_text()
a = s.index("at::Tensor fused_experts_cpu(")
b = s.index("// shared expert kernel", a)
part = s[a:b]
part = once(
    part,
    "    const std::optional<std::string>& activation) {\n",
    "    const std::optional<std::string>& activation,\n"
    "    at::Tensor& workspace_ids,\n"
    "    at::Tensor& workspace_data) {\n",
)
part = once(
    part,
    '  auto buffer = at::empty(\n'
    '      {max_num_tokens_padded + max_num_blocks + (num_threads + 1) * E + (E + 1) + (max_num_blocks + 1)},\n'
    '      topk_ids_.options());\n',
    '  const int64_t required_ids = max_num_tokens_padded + max_num_blocks +\n'
    '      (num_threads + 1) * E + (E + 1) + (max_num_blocks + 1);\n'
    '  TORCH_CHECK(workspace_ids.device().is_cpu() && workspace_ids.scalar_type() == at::kInt &&\n'
    '      workspace_ids.is_contiguous() && workspace_ids.numel() >= required_ids,\n'
    '      "MoE index workspace is invalid or too small: need ", required_ids);\n'
    '  at::Tensor& buffer = workspace_ids;\n',
)
part = once(
    part,
    '  auto buffer2 = at::empty({buffer_size_nbytes}, hidden_states.options().dtype(at::kChar));\n',
    '  TORCH_CHECK(workspace_data.device().is_cpu() && workspace_data.scalar_type() == at::kChar &&\n'
    '      workspace_data.is_contiguous() && workspace_data.numel() >= buffer_size_nbytes,\n'
    '      "MoE data workspace is invalid or too small: need ", buffer_size_nbytes);\n'
    '  at::Tensor& buffer2 = workspace_data;\n',
)
s = s[:a] + part + s[b:]
p.write_text(s)

registration = r'''
#include <ATen/ATen.h>
#include <torch/all.h>
#include <torch/library.h>
#include <optional>
#include <string>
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
    bool is_vnni, const std::optional<std::string>& activation,
    at::Tensor& workspace_ids, at::Tensor& workspace_data);

TORCH_LIBRARY(sgl_moe_workspace, m) {
  m.def(
      "fused_experts_cpu(Tensor hidden_states, Tensor w1, Tensor w2, Tensor topk_weights, Tensor topk_ids, bool "
      "inplace, int moe_comp_method, Tensor? w1_scale, Tensor? w2_scale, "
      "Tensor? w1_zero, Tensor? w2_zero, int[]? block_size, Tensor? w1_bias, Tensor? w2_bias, float? alpha, float? "
      "limit, bool is_vnni, str? activation, Tensor workspace_ids, Tensor workspace_data) -> Tensor");
  m.impl("fused_experts_cpu", torch::kCPU, &fused_experts_cpu);
}
'''
(SRC / "workspace_extension.cpp").write_text(registration)
sources = [str(SRC / name) for name in FILES] + [str(SRC / "workspace_extension.cpp")]
lib = load(
    name="sgl_moe_workspace_20261129",
    sources=sources,
    extra_include_paths=[str(CPU), str(AOT / "csrc"), str(AOT / "include")],
    extra_cflags=[
        "-O3", "-std=c++20", "-march=x86-64-v4", "-mavx512bf16",
        "-mavx512vnni", "-mamx-tile", "-mamx-bf16", "-mamx-int8",
        "-fopenmp", "-DSGLANG_CPU_FP8_CVT_FTZ",
    ],
    extra_ldflags=["-fopenmp"],
    build_directory=str(BUILD),
    is_python_module=False,
    verbose=True,
)
print("BUILT_LIBRARY", lib, flush=True)
