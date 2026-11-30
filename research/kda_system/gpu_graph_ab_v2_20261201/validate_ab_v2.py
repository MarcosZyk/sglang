"""Compare the new A/B wrapper with the frozen V6 serving baseline."""
from pathlib import Path
import json
import math
import torch

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
torch.set_num_threads(16)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
for rel in (
    ".cache/torch_extensions/kda_short_conv_20261127/kda_short_conv_20261127.so",
    ".cache/torch_extensions/kda_short_conv_fused_v2_20261128/kda_short_conv_fused_v2_20261128.so",
    ".cache/torch_extensions/kda_gpu_port_v6_20261130/kda_gpu_port_v6_20261130.so",
    ".cache/torch_extensions/kda_gpu_port_v7_20261201/kda_gpu_port_v7.so",
    ".cache/torch_extensions/kda_cache_vecnorm_20261201/kda_cache_vecnorm.so",
    ".cache/torch_extensions/kda_gpu_graph_baseline_v6_20261130/kda_gpu_graph_baseline_v6_20261130.so",
    ".cache/torch_extensions/kda_graph_ab_v2_20261201/kda_graph_ab_v2_20261201.so",
):
    torch.ops.load_library(str(ROOT / rel))


def error(actual, expected):
    delta = actual.double() - expected.double()
    return {
        "bitwise": bool(torch.equal(actual, expected)),
        "max_abs": float(delta.abs().max()),
        "normalized_rms": float(
            delta.square().mean().sqrt()
            / expected.double().square().mean().sqrt().clamp_min(1e-12)
        ),
    }


def case(name, lengths, heads, safe=False, decode=False, prefixes=None):
    torch.manual_seed(20261130 + sum(lengths) + heads)
    total = sum(lengths)
    channels = 3 * heads * 128
    mixed = torch.randn(total, channels, dtype=torch.bfloat16)
    raw_gate = torch.randn(total, heads * 128, dtype=torch.bfloat16)
    raw_beta = torch.randn(total, heads, dtype=torch.bfloat16)
    raw_norm_gate = torch.randn(total, heads * 128, dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, dtype=torch.float32) * 0.02
    A_log = torch.randn(heads, dtype=torch.float32) * 0.1
    dt_bias = torch.randn(heads * 128, dtype=torch.float32) * 0.1
    norm_weight = torch.randn(128, dtype=torch.bfloat16) * 0.05 + 1
    norm_bias = torch.randn(128, dtype=torch.bfloat16) * 0.01
    conv_initial = torch.randn(len(lengths) + 2, channels, 3, dtype=torch.float32) * 0.05
    kda_initial = torch.randn(len(lengths) + 2, heads, 128, 128) * 0.01
    idx = torch.arange(len(lengths), dtype=torch.int32)
    cu = torch.tensor([0] + torch.tensor(lengths).cumsum(0).tolist(), dtype=torch.int32)
    prefix = torch.tensor(prefixes or [0] * len(lengths), dtype=torch.int32)
    args = (
        mixed, raw_gate, raw_beta, raw_norm_gate, weight, None, A_log,
        dt_bias, norm_weight, norm_bias,
    )
    end = (idx, cu, prefix, -5.0 if safe else float("nan"), 1e-6, decode)
    ref_conv, ref_state = conv_initial.clone(), kda_initial.clone()
    torch.ops.kda_gpu_graph_baseline_v6.reserve_forward_workspace(mixed, total, heads)
    ref, _ = torch.ops.kda_gpu_graph_baseline_v6.forward(
        *args, ref_conv, ref_state, *end, False
    )
    results = {}
    for variant, label in ((0, "gpu_flow"), (1, "amx")):
        conv, state = conv_initial.clone(), kda_initial.clone()
        torch.ops.kda_graph_ab_v2.reserve_forward_workspace(mixed, total, heads)
        output, phase = torch.ops.kda_graph_ab_v2.forward(
            *args, conv, state, *end, variant, True
        )
        results[label] = {
            "output": error(output, ref),
            "conv": error(conv, ref_conv),
            "state": error(state, ref_state),
            "phase_ms": [float(x) for x in phase.tolist()],
        }
        assert results[label]["conv"]["bitwise"], (name, label, results[label])
        assert len(phase) == 5
        assert min(results[label]["phase_ms"][:5]) >= 0
    assert results["gpu_flow"]["output"]["bitwise"], (name, results)
    assert results["gpu_flow"]["state"]["bitwise"], (name, results)
    assert results["amx"]["output"]["normalized_rms"] < 0.03, (name, results)
    assert results["amx"]["state"]["normalized_rms"] < 0.03, (name, results)
    return {"name": name, "lengths": lengths, "heads": heads,
            "safe": safe, "decode": decode, "variants": results}


rows = [
    case("small_regular", [17], 2),
    case("small_safe_ragged", [65, 33], 2, safe=True, prefixes=[0, 7]),
    case("large_a3b_regular", [1024], 32),
    case("large_a3b_safe", [1024], 32, safe=True),
    case("large_a3b_4096", [4096], 32),
    case("decode_b1", [1], 2, decode=True),
    case("decode_a3b", [1], 32, decode=True),
]
out = ROOT / "reports/kda_system/gpu_graph_ab_v2_20261201"
out.mkdir(parents=True, exist_ok=True)
(out / "validation.json").write_text(json.dumps({"complete": True, "rows": rows}, indent=2) + "\n")
print("KDA_GRAPH_AB_VALIDATION_COMPLETE", len(rows), flush=True)
