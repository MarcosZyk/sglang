"""Bitwise and clock sanity check for the A/B MoE phase diagnostic clone."""
import json
from pathlib import Path
import torch
import sgl_kernel
from runtime import required_capacity

torch.set_num_threads(4)
torch.manual_seed(20261129)
torch.ops.load_library("/workspace/.cache/moe_workspace_20261129/build/sgl_moe_workspace_20261129.so")
torch.ops.load_library("/workspace/.cache/moe_workspace_breakdown_20261129/build/sgl_moe_workspace_breakdown_20261129.so")
M, K, N, E, TOPK = 128, 64, 32, 4, 2
ids_elements, data_bytes = required_capacity(M, K, N, E, TOPK, 4)
ids_workspace = torch.empty(ids_elements, dtype=torch.int32)
data_workspace = torch.empty(data_bytes, dtype=torch.int8)
w1 = torch.ops.sgl_kernel.convert_weight_packed(torch.randn(E, 2*N, K, dtype=torch.bfloat16))
w2 = torch.ops.sgl_kernel.convert_weight_packed(torch.randn(E, K, N, dtype=torch.bfloat16))
rows = []
for tokens in (64, 128, 32, 128):
    x = torch.randn(tokens, K, dtype=torch.bfloat16)
    topk_ids = torch.randint(E, (tokens, TOPK), dtype=torch.int32)
    weights = torch.rand(tokens, TOPK, dtype=torch.float32)
    weights /= weights.sum(dim=-1, keepdim=True)
    args = (x, w1, w2, weights, topk_ids, False, 0,
            None, None, None, None, None, None, None, None, None, True, "silu")
    original = torch.ops.sgl_kernel.fused_experts_cpu(*args)
    production = torch.ops.sgl_moe_workspace.fused_experts_cpu(
        *args, ids_workspace, data_workspace
    )
    a, atimes = torch.ops.sgl_moe_workspace_breakdown.fused_experts_cpu(
        *args, ids_workspace, data_workspace, False
    )
    b, btimes = torch.ops.sgl_moe_workspace_breakdown.fused_experts_cpu(
        *args, ids_workspace, data_workspace, True
    )
    all_equal = all(torch.equal(original, value) for value in (production, a, b))
    for times in (atimes, btimes):
        t = times.tolist()
        assert len(t) == 9
        assert abs(sum(t[:7]) - t[7]) < 0.01, t
        assert t[8] >= t[7], t
    rows.append(dict(tokens=tokens, all_equal=all_equal))
    assert all_equal
print(json.dumps(dict(rows=rows, clocks_consistent=True)), flush=True)
