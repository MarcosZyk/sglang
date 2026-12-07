"""Check timing clone against installed fused MoE on a deterministic BF16 case."""
import json
from pathlib import Path
import torch
import sgl_kernel

torch.set_num_threads(4)
torch.manual_seed(20261129)
lib = Path("/workspace/.cache/moe_phase_profile_20261129/build/sgl_moe_phase_20261129.so")
torch.ops.load_library(str(lib))
M, K, N, E, TOPK = 64, 64, 32, 4, 2
x = torch.randn(M, K, dtype=torch.bfloat16)
w1 = torch.randn(E, 2 * N, K, dtype=torch.bfloat16)
w2 = torch.randn(E, K, N, dtype=torch.bfloat16)
pw1 = torch.ops.sgl_kernel.convert_weight_packed(w1)
pw2 = torch.ops.sgl_kernel.convert_weight_packed(w2)
ids = torch.randint(E, (M, TOPK), dtype=torch.int32)
weights = torch.rand(M, TOPK, dtype=torch.float32)
weights /= weights.sum(dim=-1, keepdim=True)
args = (x, pw1, pw2, weights, ids, False, 0, None, None, None, None, None, None, None, None, None, True, "silu")
reference = torch.ops.sgl_kernel.fused_experts_cpu(*args)
candidate, times = torch.ops.sgl_moe_phase.fused_experts_cpu(*args)
out = {
    "equal": bool(torch.equal(reference, candidate)),
    "max_abs": float((reference.float() - candidate.float()).abs().max()),
    "times_ms": times.tolist(),
    "sum_consistent": abs(sum(times.tolist()[:7]) - float(times[7])) < 0.01 and float(times[8]) >= float(times[7]),
}
print(json.dumps(out), flush=True)
assert out["equal"] and out["sum_consistent"]
