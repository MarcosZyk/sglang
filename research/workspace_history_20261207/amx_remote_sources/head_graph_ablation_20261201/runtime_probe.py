"""Diagnostic direct core pair immediately before selected serving layer1 KDA graph."""
from pathlib import Path
import time

import torch
import runtime_study

ROOT = Path("/workspace")
CAPTURE = (ROOT / "reports/kda_system/cooperative_head_20261130/fused_gate_20261201"
           / "capture_20261201T021443Z/raw_a3b_layer1_4096.pt")
_COUNT = 0


def _prepare():
    data = torch.load(CAPTURE, map_location="cpu", weights_only=False)
    tokens, heads, width = data["q"].shape
    assert (tokens, heads, width) == (4096, 32, 128)
    joined = torch.cat([data[name].reshape(tokens, heads * width)
                        for name in ("q", "k", "v")], dim=1)
    q, k, v = (joined.narrow(1, part * heads * width, heads * width)
              .view(tokens, heads, width) for part in range(3))
    raw = data["raw_gate"].reshape(tokens, heads, width).float()
    bias = data["dt_bias"].reshape(1, heads, width).float()
    factor = data["A_log"].reshape(1, heads, 1).float().exp()
    gate = (-torch.nn.functional.softplus(raw + bias) * factor).contiguous()
    beta = data["raw_beta"].float().sigmoid().contiguous()
    initial = data["initial_state"].clone()
    states = {"owner": initial.clone(), "team": initial.clone()}
    indices = data["idx"].to(torch.int32).contiguous()
    boundaries = data["cu"].to(torch.int32).contiguous()
    assert q.stride() == (12288, 128, 1)
    assert gate.shape == q.shape and beta.shape == (tokens, heads)

    def direct(arm):
        states[arm].copy_(initial)
        started = time.perf_counter_ns()
        if arm == "owner":
            output, returned = torch.ops.kda_cache_vecnorm.reference(
                q, k, v, gate, beta, states[arm], indices, boundaries, 32, 7, 447)
        else:
            output, returned = torch.ops.kda_cache_team.prefill(
                q, k, v, gate, beta, states[arm], indices, boundaries,
                32, 2, 8, 0, 0, 0, True)
        ms = (time.perf_counter_ns() - started) / 1e6
        assert returned.data_ptr() == states[arm].data_ptr()
        return output, ms

    output_owner, _ = direct("owner")
    output_team, _ = direct("team")
    assert torch.equal(output_owner, output_team)
    assert torch.equal(states["owner"], states["team"])
    del output_owner, output_team
    return direct, states, q.stride()


def install():
    original = torch.ops.kda_graph_ab_v2.forward
    prepared = None

    def wrapped(*args, **kwargs):
        global _COUNT
        nonlocal prepared
        record = runtime_study._CURRENT.get()
        if record is None or record["mode"] != "EXTEND" or record["tokens"] != 4096:
            return original(*args, **kwargs)
        if prepared is None:
            prepared = _prepare()
        direct, states, stride = prepared
        order = ("owner", "team") if _COUNT % 2 == 0 else ("team", "owner")
        _COUNT += 1
        pair = {}
        outputs = {}
        for arm in order:
            outputs[arm], pair[arm] = direct(arm)
        assert torch.equal(outputs["owner"], outputs["team"])
        assert torch.equal(states["owner"], states["team"])
        record["direct_core_probe"] = {
            "order": list(order), "ms": pair,
            "trace": str(CAPTURE), "q_stride": list(stride)
        }
        del outputs
        return original(*args, **kwargs)

    torch.ops.kda_graph_ab_v2.forward = wrapped
    print("KDA in-serving direct core pair probe installed", flush=True)
