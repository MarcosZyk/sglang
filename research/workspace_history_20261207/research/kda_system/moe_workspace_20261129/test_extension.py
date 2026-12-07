"""Compare reusable BF16 MoE scratch with the installed SGLang operator."""
import json
from pathlib import Path

import torch
import sgl_kernel
from runtime import required_capacity

torch.set_num_threads(4)
torch.manual_seed(20261129)
torch.ops.load_library(
    str(Path("/workspace/.cache/moe_workspace_20261129/build/sgl_moe_workspace_20261129.so"))
)
M, K, N, E, TOPK = 128, 64, 32, 4, 2
ids_capacity, data_capacity = required_capacity(M, K, N, E, TOPK, 4)
ids_workspace = torch.empty(ids_capacity, dtype=torch.int32)
data_workspace = torch.empty(data_capacity, dtype=torch.int8)
ids_workspace.zero_()
data_workspace.zero_()
pointers = (ids_workspace.data_ptr(), data_workspace.data_ptr())
w1 = torch.ops.sgl_kernel.convert_weight_packed(torch.randn(E, 2 * N, K, dtype=torch.bfloat16))
w2 = torch.ops.sgl_kernel.convert_weight_packed(torch.randn(E, K, N, dtype=torch.bfloat16))
rows = []
for tokens in (64, 128, 32, 128):
    x = torch.randn(tokens, K, dtype=torch.bfloat16)
    expert_ids = torch.randint(E, (tokens, TOPK), dtype=torch.int32)
    weights = torch.rand(tokens, TOPK, dtype=torch.float32)
    weights /= weights.sum(dim=-1, keepdim=True)
    args = (
        x, w1, w2, weights, expert_ids, False, 0,
        None, None, None, None, None, None, None, None, None, True, "silu"
    )
    reference = torch.ops.sgl_kernel.fused_experts_cpu(*args)
    candidate = torch.ops.sgl_moe_workspace.fused_experts_cpu(
        *args, ids_workspace, data_workspace
    )
    equal = torch.equal(reference, candidate)
    delta = float((reference.float() - candidate.float()).abs().max())
    rows.append(dict(tokens=tokens, equal=equal, max_abs=delta))
    assert equal, rows[-1]
assert pointers == (ids_workspace.data_ptr(), data_workspace.data_ptr())
try:
    torch.ops.sgl_moe_workspace.fused_experts_cpu(
        *args, ids_workspace, data_workspace[:1]
    )
except RuntimeError as exc:
    assert "workspace" in str(exc).lower(), str(exc)
else:
    raise AssertionError("Undersized scratch was accepted")
print(json.dumps(dict(rows=rows, pointer_stable=True, undersized_rejected=True)), flush=True)
