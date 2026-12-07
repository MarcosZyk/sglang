"""Reproduce the normal SGLang extend return contract without a model load."""
from pathlib import Path
import sys
assert Path("/.dockerenv").exists()
sys.path.insert(0, "/workspace/research/kda_system/serving_layer_ablation_20261126")
import torch
import kda_runtime
torch.set_num_threads(1)
kda_runtime.install()
from sglang.srt.layers.attention.linear.kernels import kda_triton
q = torch.zeros((1, 1, 32, 128), dtype=torch.bfloat16)
k = q.clone()
v = q.clone()
g = torch.full((1, 1, 32, 128), -0.5)
beta = torch.ones((1, 1, 32))
states = torch.zeros((2, 32, 128, 128), dtype=torch.float32)
indices = torch.tensor([0], dtype=torch.int32)
cu = torch.tensor([0, 1], dtype=torch.int32)
for variant in ("baseline", "optimized"):
    kda_runtime.VARIANT = variant
    states.zero_()
    out = kda_triton.chunk_kda(
        q=q, k=k, v=v, g=g, beta=beta, initial_state=states,
        initial_state_indices=indices, cu_seqlens=cu,
        output_intermediate_states=False)
    assert isinstance(out, torch.Tensor), (variant, type(out))
    assert out.shape == q.shape and bool(out.isfinite().all()), variant
    print("NORMAL EXTEND CONTRACT", variant, tuple(out.shape), flush=True)
