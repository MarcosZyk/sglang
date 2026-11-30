"""Independent FP64 recurrence checks for the prepared-prefix experiment path."""
from pathlib import Path
import hashlib
import json
import math
import torch

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
SOURCE = Path(__file__).resolve().parent
torch.set_num_threads(16)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
torch.ops.load_library(str(ROOT / ".cache/torch_extensions/kda_gpu_port_v6_20261130/kda_gpu_port_v6_20261130.so"))
torch.ops.load_library(str(ROOT / ".cache/torch_extensions/kda_gpu_port_v5_20261111/kda_gpu_port_v5.so"))


def error(actual, expected):
    d = actual.double() - expected.double()
    denom = expected.double().square().mean().sqrt().clamp_min(1e-12)
    return {
        "finite": bool(actual.isfinite().all()),
        "max_abs": float(d.abs().max()) if d.numel() else 0.0,
        "normalized_rms": float(d.square().mean().sqrt() / denom) if d.numel() else 0.0,
    }


def oracle(q, k, v, g, beta, initial, idx, cu):
    q, k, v, g, beta = [x.double() for x in (q, k, v, g, beta)]
    q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt() / math.sqrt(128)
    k = k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    state = initial.double().clone()
    output = torch.zeros_like(v)
    for n, slot in enumerate(idx.tolist()):
        if slot < 0:
            continue
        live = state[slot]
        for t in range(int(cu[n]), int(cu[n + 1])):
            live.mul_(g[t].exp()[:, None, :])
            prediction = torch.bmm(live, k[t].unsqueeze(-1)).squeeze(-1)
            delta = beta[t, :, None] * (v[t] - prediction)
            live.add_(delta[:, :, None] * k[t, :, None, :])
            output[t] = torch.bmm(live, q[t].unsqueeze(-1)).squeeze(-1)
    return output, state


def prefix_from_gate(g, cu, chunk=64):
    prefix = torch.empty_like(g)
    for n in range(cu.numel() - 1):
        for start in range(int(cu[n]), int(cu[n + 1]), chunk):
            end = min(start + chunk, int(cu[n + 1]))
            prefix[start:end] = g[start:end].cumsum(0)
    return prefix


def case(name, lengths, heads, safe, seed):
    torch.manual_seed(seed)
    total = sum(lengths)
    q = torch.randn(total, heads, 128, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q) * 0.1
    raw = torch.randn(total, heads, 128)
    g = -5.0 * torch.sigmoid(raw) if safe else -torch.nn.functional.softplus(raw)
    beta = torch.sigmoid(torch.randn(total, heads))
    initial = torch.randn(len(lengths) + 2, heads, 128, 128) * 0.01
    idx = torch.arange(len(lengths), dtype=torch.int32)
    cu = torch.tensor([0] + torch.tensor(lengths).cumsum(0).tolist(), dtype=torch.int32)
    prefix = prefix_from_gate(g, cu)
    expect_output, expect_state = oracle(q, k, v, g, beta, initial, idx, cu)
    current = initial.clone()
    actual, returned, stats = torch.ops.kda_gpu_port_v6.core_prefill_prefix(
        q, k, v, prefix, beta, current, idx, cu, 64, True, safe, True
    )
    old = initial.clone()
    previous, _ = torch.ops.kda_gpu_port_v5.core(
        q, k, v, g, beta, old, idx, cu, 64, True, True
    )
    result = {
        "name": name, "lengths": lengths, "heads": heads, "safe_gate": safe,
        "output": error(actual, expect_output), "state": error(current, expect_state),
        "vs_v5_output": error(actual, previous), "vs_v5_state": error(current, old),
        "phase_ms": [float(x) for x in stats.tolist()],
        "returned_state_alias": returned.data_ptr() == current.data_ptr(),
    }
    assert result["returned_state_alias"]
    assert len(result["phase_ms"]) == 8 and min(result["phase_ms"]) >= 0
    assert result["output"]["finite"] and result["state"]["finite"]
    assert result["output"]["normalized_rms"] < 0.02, result
    assert result["state"]["normalized_rms"] < 0.02, result
    return result


rows = [
    case("standard_small_tail", [17], 2, False, 1),
    case("safe_small_ragged", [65, 33], 2, True, 2),
    case("standard_large_A3B", [513], 32, False, 3),
    case("safe_large_A3B", [513], 32, True, 4),
    case("standard_multiseq_tail", [65, 1, 127], 4, False, 5),
]
out = ROOT / "reports/kda_system/gpu_graph_cpu_baseline_v6_20261130"
out.mkdir(parents=True, exist_ok=True)
receipt = {
    "complete": True,
    "rows": rows,
    "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "binary_sha256": hashlib.sha256(
        (ROOT / ".cache/torch_extensions/kda_gpu_port_v6_20261130/kda_gpu_port_v6_20261130.so").read_bytes()
    ).hexdigest(),
}
(out / "core_validation.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("GPU_GRAPH_V6_CORE_FP64_VALIDATION_COMPLETE", len(rows), flush=True)
