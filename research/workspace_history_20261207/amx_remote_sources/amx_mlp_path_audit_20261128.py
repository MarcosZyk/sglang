"""Compare K3 dense MLP projections with SGLang's prepacked CPU linear kernel.

Run inside amx-a3b-bench: /opt/.venv/bin/python /workspace/research/kda_system/amx_mlp_path_audit_20261128.py
"""
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, "/workspace/research/kda_system")
from balanced_affinity import configure, verify

cpus = configure(64)

import torch
import torch.nn.functional as F
import sgl_kernel
from safetensors import safe_open
from sglang.srt.utils import cpu_has_amx_support

torch.set_num_threads(64)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
torch.manual_seed(20261128)

path = Path("/workspace/.cache/kda_trained/layer0_dense_extra.safetensors")
prefix = "language_model.model.layers.0.mlp."
with safe_open(str(path), framework="pt") as source:
    gate = source.get_tensor(prefix + "gate_proj.weight")
    up = source.get_tensor(prefix + "up_proj.weight")
    down = source.get_tensor(prefix + "down_proj.weight")

assert gate.dtype == up.dtype == down.dtype == torch.bfloat16
assert tuple(gate.shape) == tuple(up.shape) == (33792, 7168)
assert tuple(down.shape) == (7168, 33792)
assert cpu_has_amx_support()

x = torch.randn((1024, 7168), dtype=torch.bfloat16)
gate_up_weight = torch.cat((gate, up), dim=0)
pack_start = time.perf_counter_ns()
packed_gate_up = torch.ops.sgl_kernel.convert_weight_packed(gate_up_weight)
packed_down = torch.ops.sgl_kernel.convert_weight_packed(down)
pack_ms = (time.perf_counter_ns() - pack_start) / 1e6

def plain_gate_up():
    return torch.cat((F.linear(x, gate), F.linear(x, up)), dim=-1)

def packed_gate_up_fn():
    return torch.ops.sgl_kernel.weight_packed_linear(x, packed_gate_up, None, True)

reference_gate_up = plain_gate_up()
actual_gate_up = packed_gate_up_fn()
gate_up_diff = reference_gate_up.float() - actual_gate_up.float()
gate_up_error = {
    "max_abs": gate_up_diff.abs().max().item(),
    "normalized_rms": (
        gate_up_diff.square().mean().sqrt()
        / reference_gate_up.float().square().mean().sqrt().clamp_min(1e-12)
    ).item(),
}
assert gate_up_error["normalized_rms"] < 0.02
del reference_gate_up, actual_gate_up, gate_up_diff

activated = torch.randn((1024, 33792), dtype=torch.bfloat16)
def plain_down():
    return F.linear(activated, down)

def packed_down_fn():
    return torch.ops.sgl_kernel.weight_packed_linear(activated, packed_down, None, True)

reference_down = plain_down()
actual_down = packed_down_fn()
down_diff = reference_down.float() - actual_down.float()
down_error = {
    "max_abs": down_diff.abs().max().item(),
    "normalized_rms": (
        down_diff.square().mean().sqrt()
        / reference_down.float().square().mean().sqrt().clamp_min(1e-12)
    ).item(),
}
assert down_error["normalized_rms"] < 0.02
del reference_down, actual_down, down_diff

def bench(fn):
    fn()
    times = []
    for _ in range(5):
        start = time.perf_counter_ns()
        result = fn()
        times.append((time.perf_counter_ns() - start) / 1e6)
        del result
    return {"median_ms": statistics.median(times), "samples_ms": times}

result = {
    "amx_available": cpu_has_amx_support(),
    "torch_version": torch.__version__,
    "affinity": verify(64, cpus),
    "dtype": str(x.dtype),
    "tokens": x.shape[0],
    "hidden_size": x.shape[1],
    "intermediate_size": gate.shape[0],
    "prepack_once_ms": pack_ms,
    "gate_up_error": gate_up_error,
    "down_error": down_error,
    "plain_gate_up": bench(plain_gate_up),
    "packed_gate_up": bench(packed_gate_up_fn),
    "plain_down": bench(plain_down),
    "packed_down": bench(packed_down_fn),
}
print("AMX_MLP_PATH_AUDIT " + json.dumps(result, separators=(",", ":")), flush=True)
