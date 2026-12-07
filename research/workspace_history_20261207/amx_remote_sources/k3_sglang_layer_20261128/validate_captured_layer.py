"""Compare the native SGLang K3 layer output with an independent CPU layer calculation."""
import hashlib
import json
from pathlib import Path
import sys

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
SYS = ROOT / "research/kda_system"
sys.path.insert(0, str(SYS))
from balanced_affinity import configure
configure(64)

import torch
import torch.nn.functional as F
from complete_layer_impl import DenseLayer, weights, error, H, D, EPS, CONFIG

torch.set_num_threads(64)
torch.set_grad_enabled(False)
sys.path.insert(0, str(SYS / "gpu_graph_cpu_baseline_20261128"))
import unified_runtime_baseline
unified_runtime_baseline.load()

folder = Path(sys.argv[1])
assert folder.is_dir() and folder.is_relative_to(ROOT / "reports/kda_system/k3_sglang_layer_20261128")
capture = torch.load(folder / "layer_io.pt", map_location="cpu", weights_only=True)
attention_capture = (torch.load(folder / "attention_io.pt", map_location="cpu", weights_only=True)
                     if (folder / "attention_io.pt").exists() else None)
hidden = capture["input"]
expected = capture["output"]
assert hidden.shape == (1024, 7168) and expected.shape == hidden.shape
w = weights()
layer = DenseLayer(w)
normalized = layer.norm(hidden, "input_layernorm")
mixed = torch.cat([
    F.linear(normalized, w[f"self_attn.{part}_proj.weight"])
    for part in ("q", "k", "v")
], dim=-1).contiguous()
raw_gate = F.linear(
    F.linear(normalized, w["self_attn.f_a_proj.weight"]),
    w["self_attn.f_b_proj.weight"],
).contiguous()
raw_beta = F.linear(normalized, w["self_attn.b_proj.weight"]).contiguous()
norm_gate = F.linear(normalized, w["self_attn.g_proj.weight"]).contiguous()
conv_weight = torch.cat([
    w[f"self_attn.{part}_conv1d.weight"].float().reshape(H * D, -1)
    for part in ("q", "k", "v")
], dim=0).contiguous()
conv_state = (attention_capture["conv_before"].clone() if attention_capture is not None
              else torch.zeros(1, 3 * H * D, 3, dtype=torch.float32))
core_state = (attention_capture["core_before"].clone() if attention_capture is not None
              else torch.zeros(1, H, D, D, dtype=torch.float32))
indices = torch.zeros(1, dtype=torch.int32)
cu = torch.tensor([0, hidden.shape[0]], dtype=torch.int32)
prefix = torch.zeros(1, dtype=torch.int32)
if attention_capture is not None:
    assert torch.equal(attention_capture["cu"], cu)
    assert torch.equal(attention_capture["prefix"], prefix)
initial_state_rms = {
    "conv": float(conv_state.float().square().mean().sqrt()),
    "core": float(core_state.float().square().mean().sqrt()),
}
torch.ops.kda_gpu_graph_baseline.reserve_forward_workspace(mixed, hidden.shape[0], H)
core, phases = torch.ops.kda_gpu_graph_baseline.forward(
    mixed, raw_gate, raw_beta, norm_gate,
    conv_weight, None, w["self_attn.A_log"], w["self_attn.dt_bias"],
    w["self_attn.o_norm.weight"], None,
    conv_state, core_state, indices, cu, prefix, -5.0, float(EPS), False, True,
)
attn = F.linear(core, w["self_attn.o_proj.weight"])
rows = torch.stack([hidden, attn], dim=1).float()
rows_normed = rows * torch.rsqrt(rows.square().mean(-1, keepdim=True) + EPS)
combined_weight = (w["mlp_res_norm.weight"].float()
                   * w["mlp_res_proj.weight"].squeeze(0).float())
scores = (rows_normed * combined_weight).sum(-1)
bank_mixed = (scores.softmax(-1).unsqueeze(-1) * rows).sum(1).to(hidden.dtype)
mlp_input = layer.norm(bank_mixed, "post_attention_layernorm")
gate_up = layer.mlp_gate_up(mlp_input)
gate, up = (part.float() for part in gate_up.chunk(2, dim=-1))
situ_beta = CONFIG["activation_situ_beta"]
linear_beta = CONFIG["activation_situ_linear_beta"]
gate = situ_beta * torch.tanh(gate / situ_beta) * gate.sigmoid()
up = linear_beta * torch.tanh(up / linear_beta)
mlp_only = F.linear((gate * up).to(mlp_input.dtype), w["mlp.down_proj.weight"])
completed_sum = attn + mlp_only
actual = mlp_only  # K3's FFN boundary carries the attention residual separately.
attention_internal_errors = {}
if attention_capture is not None:
    for key, computed in (("attention_input", normalized),
                          ("mixed", mixed),
                          ("beta", raw_beta),
                          ("forget", raw_gate),
                          ("norm_gate", norm_gate),
                          ("operator_output", core),
                          ("projected", attn)):
        attention_internal_errors[key] = error(computed, attention_capture[key])
intermediate_errors = {}
for key, computed in (("attention_input", normalized),
                      ("attention_output", attn),
                      ("mlp_input", mlp_input),
                      ("mlp_output", mlp_only)):
    if key in capture:
        intermediate_errors[key] = error(computed, capture[key])
result = error(actual, expected)
candidates = {"attention_only": error(attn, expected),
              "mlp_only": result,
              "attention_plus_mlp": error(completed_sum, expected)}
validated = (result["finite"] and result["normalized_rms"] < 0.02
             and all(row["finite"] and row["normalized_rms"] < 0.02
                     for row in (*intermediate_errors.values(), *attention_internal_errors.values())))
receipt = {
    "complete": validated,
    "scope": "K3 trained layer0; 1024-token SGLang serving input; independent native layer-return calculation",
    "residual_semantics": "K3 FFN boundary returns the MLP contribution and carries the attention residual separately", 
    "input_shape": list(hidden.shape),
    "output_error": result,
    "candidate_errors": candidates,
    "intermediate_errors": intermediate_errors,
    "attention_internal_errors": attention_internal_errors,
    "initial_state_rms": initial_state_rms,
    "rms": {"expected": float(expected.float().square().mean().sqrt()),
            "attn": float(attn.float().square().mean().sqrt()),
            "mlp": float(mlp_only.float().square().mean().sqrt()),
            "completed_sum": float(completed_sum.float().square().mean().sqrt())},
    "operator_phases_ms": phases.tolist(),
    "capture_sha256": hashlib.sha256((folder / "layer_io.pt").read_bytes()).hexdigest(),
}
(folder / "layer_validation.json").write_text(json.dumps(receipt, indent=2) + "\n")
assert validated, {"output": result, "intermediate": intermediate_errors,
                   "attention": attention_internal_errors}
print("K3_SGLANG_LAYER_VALIDATION_COMPLETE", json.dumps({"rms": receipt["rms"], "state": initial_state_rms, "intermediates": intermediate_errors, "attention": attention_internal_errors}), flush=True)
