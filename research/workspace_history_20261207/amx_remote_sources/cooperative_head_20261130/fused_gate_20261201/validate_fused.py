"""Numerical checks for raw-gate/beta fusion against the unfused graph."""
from pathlib import Path
import datetime
import hashlib
import json
import math
import sys

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
HERE = Path(__file__).resolve().parent
OUT = ROOT / "reports/kda_system/cooperative_head_20261130/fused_gate_20261201"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "research/kda_system"))
from balanced_affinity import configure, verify
cpus = configure(64)
import torch
torch.set_grad_enabled(False)
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
for rel in (
    ".cache/torch_extensions/kda_cache_vecnorm_20261201/kda_cache_vecnorm.so",
    ".cache/torch_extensions/kda_cache_team_only_e2e_20261201/kda_cache_team_only_e2e_20261201.so",
    ".cache/torch_extensions/kda_cache_fused_gate_20261201/kda_cache_fused_gate_20261201.so",
):
    torch.ops.load_library(str(ROOT / rel))


def error(actual, expected):
    delta = actual.float() - expected.float()
    denom = expected.float().square().mean().sqrt().clamp_min(1e-12)
    return {
        "finite": bool(torch.isfinite(actual).all()),
        "bitwise": bool(torch.equal(actual, expected)),
        "max_abs": float(delta.abs().max()) if delta.numel() else 0.0,
        "normalized_rms": float(delta.square().mean().sqrt() / denom) if delta.numel() else 0.0,
    }


def activate(raw_gate, raw_beta, A_log, dt_bias, T, H, bound):
    x = raw_gate.float().reshape(T, H, 128).contiguous().clone()
    x.add_(dt_bias.float().reshape(1, H, 128))
    factor = A_log.float().reshape(1, H, 1).clone().exp_()
    if math.isnan(bound):
        x.copy_(torch.nn.functional.softplus(x, beta=1, threshold=20))
        factor.neg_()
        x.mul_(factor)
    else:
        x.mul_(factor).sigmoid_().mul_(bound)
    beta = raw_beta.float().reshape(T, H).sigmoid().contiguous()
    return x, beta


def make_case(lengths, H, seed, dtype, bound, noncompact=False, extreme=False, slots=None):
    torch.manual_seed(seed)
    T = sum(lengths)
    q = torch.randn(T, H, 128).bfloat16()
    k = torch.randn(T, H, 128).bfloat16()
    v = (torch.randn(T, H, 128) * 0.1).bfloat16()
    width = H * (2 if noncompact else 1)
    raw_gate = torch.randn(T, width, 128).to(dtype)
    raw_beta = torch.randn(T, width).to(dtype)
    if noncompact:
        raw_gate = raw_gate[:, ::2, :]
        raw_beta = raw_beta[:, ::2]
    A_log = (torch.randn(H) * 0.1).to(dtype)
    dt_bias = (torch.randn(H, 128) * 0.1).to(dtype)
    if extreme and T:
        values = torch.tensor([-100., -25., -1., 0., 1., 19.99, 20.01, 100.],
                              dtype=dtype)
        raw_gate[:] = values.repeat(16).view(1, 1, 128)
        raw_beta[:] = values[0]
        raw_beta[1::2] = values[-1]
        A_log.zero_()
        dt_bias.zero_()
    if slots is None:
        slots = list(range(len(lengths)))
    idx = torch.tensor(slots, dtype=torch.int32)
    cu = torch.tensor([0, *[sum(lengths[:n]) for n in range(1, len(lengths) + 1)]],
                      dtype=torch.int32)
    initial = torch.randn(max(3, max(slots, default=-1) + 3), H, 128, 128) * 0.01
    return q, k, v, raw_gate, raw_beta, A_log, dt_bias, initial, idx, cu


def check(name, params, bound):
    q, k, v, raw_gate, raw_beta, A_log, dt_bias, initial, idx, cu = params
    T, H = q.shape[:2]
    gate, beta = activate(raw_gate, raw_beta, A_log, dt_bias, T, H, bound)
    pa, pb = torch.ops.kda_cache_fused_gate.probe(
        q, k, raw_gate, raw_beta, A_log, dt_bias, bound)
    alpha_error, beta_error = error(pa, gate.exp()), error(pb, beta)
    assert alpha_error["normalized_rms"] < 1e-6, (name, "alpha", alpha_error)
    assert beta_error["normalized_rms"] < 1e-6, (name, "beta", beta_error)
    ref_state = initial.clone()
    ref, _ = torch.ops.kda_cache_vecnorm.reference(
        q, k, v, gate, beta, ref_state, idx, cu, 32, 8, 447)
    team_state = initial.clone()
    team, _ = torch.ops.kda_cache_team.prefill(
        q, k, v, gate, beta, team_state, idx, cu, 32, 2, 8, 0, 0, 0, True)
    assert torch.equal(ref, team) and torch.equal(ref_state, team_state), name
    arms = []
    first_output = first_state = None
    for label, pv, window, prep_mode in (
        ("solo", 1, 1, 0), ("team_w8", 2, 8, 0), ("replicated", 2, 1, 1)
    ):
        state = initial.clone()
        output, returned = torch.ops.kda_cache_fused_gate.prefill(
            q, k, v, raw_gate, raw_beta, A_log, dt_bias, bound,
            state, idx, cu, 32, pv, window, 0, prep_mode, 0, True)
        assert returned.data_ptr() == state.data_ptr()
        assert bool(torch.isfinite(output).all()) and bool(torch.isfinite(state).all())
        if first_output is None:
            first_output, first_state = output, state
        else:
            assert torch.equal(output, first_output) and torch.equal(state, first_state), (
                name, label, "fused-arm mismatch")
        oe, se = error(output, ref), error(state, ref_state)
        assert oe["normalized_rms"] < 1e-5 and se["normalized_rms"] < 1e-5, (
            name, label, oe, se)
        arms.append({"arm": label, "output": oe, "state": se})
    print("FUSED_GATE_VALIDATED", name, arms[1]["output"]["normalized_rms"],
          arms[1]["state"]["normalized_rms"], flush=True)
    return {"name": name, "lengths": (cu[1:] - cu[:-1]).tolist(), "heads": H,
            "dtype": str(raw_gate.dtype), "safe": not math.isnan(bound),
            "noncompact": not raw_gate.is_contiguous(), "alpha_error": alpha_error,
            "beta_error": beta_error, "arms": arms}


cases = [
    ("normal_L1", [1], 2, torch.bfloat16, math.nan, False, False, None),
    ("normal_L16", [16], 2, torch.bfloat16, math.nan, False, False, None),
    ("normal_L17", [17], 2, torch.bfloat16, math.nan, False, False, None),
    ("normal_L33", [33], 2, torch.bfloat16, math.nan, False, False, None),
    ("normal_L257", [257], 2, torch.bfloat16, math.nan, False, False, None),
    ("normal_fp32_H2_B1", [33], 2, torch.float32, math.nan, False, False, None),
    ("normal_bf16_H4_B2", [33, 64], 4, torch.bfloat16, math.nan, False, False, None),
    ("normal_fp32_H4_B2", [33, 64], 4, torch.float32, math.nan, False, False, None),
    ("normal_fp32_noncompact", [33, 64], 4, torch.float32, math.nan, True, False, None),
    ("safe_ragged_invalid", [0, 17, 65, 0], 2, torch.bfloat16, -5., False, False,
     [-1, 1, 2, -1]),
    ("normal_extreme", [32], 2, torch.float32, math.nan, False, True, None),
    ("safe_extreme", [32], 2, torch.bfloat16, -5., False, True, None),
    ("normal_H32_L1024", [1024], 32, torch.bfloat16, math.nan, False, False, None),
]
rows = [check(name, make_case(lengths, H, 73000 + n, dtype, bound, noncompact,
                              extreme, slots), bound)
        for n, (name, lengths, H, dtype, bound, noncompact, extreme, slots)
        in enumerate(cases)]
binary = ROOT / ".cache/torch_extensions/kda_cache_fused_gate_20261201/kda_cache_fused_gate_20261201.so"
result = {"complete": True, "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
          "rows": rows, "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
          "source_sha256": hashlib.sha256((HERE / "fused_prepare.inc").read_bytes()).hexdigest(),
          "affinity": verify(64, cpus)}
(OUT / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
print("FUSED_GATE_VALIDATION_COMPLETE", len(rows), flush=True)
