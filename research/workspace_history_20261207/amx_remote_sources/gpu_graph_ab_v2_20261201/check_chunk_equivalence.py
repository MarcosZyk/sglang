"""Check whether one 8K KDA prefill matches two stateful 4K prefills."""
from pathlib import Path
import json
import torch

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
for rel in (
    ".cache/torch_extensions/kda_short_conv_20261127/kda_short_conv_20261127.so",
    ".cache/torch_extensions/kda_short_conv_fused_v2_20261128/kda_short_conv_fused_v2_20261128.so",
    ".cache/torch_extensions/kda_gpu_port_v7_20261201/kda_gpu_port_v7.so",
    ".cache/torch_extensions/kda_cache_vecnorm_20261201/kda_cache_vecnorm.so",
    ".cache/torch_extensions/kda_graph_ab_v2_20261201/kda_graph_ab_v2_20261201.so",
):
    torch.ops.load_library(str(ROOT / rel))
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
torch.manual_seed(20261130)

TOKENS, SPLIT, HEADS, D = 8192, 4096, 32, 128
CHANNELS = 3 * HEADS * D
mixed = torch.randn(TOKENS, CHANNELS, dtype=torch.bfloat16)
gate = torch.randn(TOKENS, HEADS * D, dtype=torch.bfloat16) * 0.5
beta = torch.randn(TOKENS, HEADS, dtype=torch.bfloat16)
norm_gate = torch.randn(TOKENS, HEADS * D, dtype=torch.bfloat16)
conv_weight = torch.randn(CHANNELS, 4, dtype=torch.float32) * 0.02
A_log = torch.randn(HEADS, dtype=torch.float32) * 0.1
dt_bias = torch.randn(HEADS * D, dtype=torch.float32) * 0.1
norm_weight = torch.randn(D, dtype=torch.bfloat16) * 0.05 + 1
norm_bias = torch.randn(D, dtype=torch.bfloat16) * 0.01
conv_initial = torch.randn(1, CHANNELS, 3, dtype=torch.float32) * 0.05
state_initial = torch.randn(1, HEADS, D, D, dtype=torch.float32) * 0.01
indices = torch.tensor([0], dtype=torch.int32)

def compare(actual, expected):
    difference = actual.float() - expected.float()
    scale = expected.float().square().mean().sqrt().clamp_min(1e-12)
    return {
        "bitwise": bool(torch.equal(actual, expected)),
        "max_abs": float(difference.abs().max()),
        "nrms": float(difference.square().mean().sqrt() / scale),
    }

def call(start, end, prefix, conv, state, variant):
    x = mixed[start:end]
    torch.ops.kda_graph_ab_v2.reserve_forward_workspace(x, end - start, HEADS)
    output, _ = torch.ops.kda_graph_ab_v2.forward(
        x, gate[start:end], beta[start:end], norm_gate[start:end],
        conv_weight, None, A_log, dt_bias, norm_weight, norm_bias,
        conv, state, indices, torch.tensor([0, end - start], dtype=torch.int32),
        torch.tensor([prefix], dtype=torch.int32),
        float("nan"), 1e-6, False, variant, False,
    )
    return output

rows = []
for variant, label in ((0, "gpu_flow_v7"), (1, "amx_vecnorm")):
    whole_conv, whole_state = conv_initial.clone(), state_initial.clone()
    whole_output = call(0, TOKENS, 0, whole_conv, whole_state, variant)
    split_conv, split_state = conv_initial.clone(), state_initial.clone()
    first_output = call(0, SPLIT, 0, split_conv, split_state, variant)
    second_output = call(SPLIT, TOKENS, SPLIT, split_conv, split_state, variant)
    split_output = torch.cat((first_output, second_output), dim=0)
    row = {
        "variant": label,
        "output": compare(split_output, whole_output),
        "convolution_state": compare(split_conv, whole_conv),
        "kda_state": compare(split_state, whole_state),
        "finite": bool(torch.isfinite(split_output).all() and torch.isfinite(split_state).all()),
    }
    rows.append(row)
    print(label, json.dumps(row), flush=True)

result = {
    "shape": {"tokens": TOKENS, "split": SPLIT, "heads": HEADS, "dimension": D},
    "seed": 20261130,
    "rows": rows,
}
assert all(row["finite"] for row in rows)
assert all(row[name]["bitwise"] for row in rows for name in
           ("output", "convolution_state", "kda_state"))
out = ROOT / "reports/kda_system/gpu_graph_ab_v2_20261201/chunk_equivalence_8k.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=2) + "\n")
print("KDA_CHUNK_EQUIVALENCE_COMPLETE", out, flush=True)
