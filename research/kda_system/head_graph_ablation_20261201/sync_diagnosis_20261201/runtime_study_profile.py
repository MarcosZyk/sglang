"""Isolated three-arm A3B KDA latency study on the existing cooperative graph."""
import contextvars
import functools
import json
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path("/workspace")
CONTROL = Path(os.environ["AMX_HEAD_ABLATION_CONTROL"])
TRACE = Path(os.environ["AMX_HEAD_ABLATION_TRACE"])
SELECTED_LAYER = 1
VARIANTS = {"head_value_only": 3, "head_team": 2}
PHASES = ("prepare", "short_conv", "gate_beta", "recurrence", "gated_norm")
_CURRENT = contextvars.ContextVar("head_ablation_record", default=None)
_ACTIVE_ATTN = contextvars.ContextVar("head_ablation_attention", default=None)
_HOOKED = set()


def _control():
    value = json.loads(CONTROL.read_text())
    assert value["variant"] in VARIANTS, value
    return value


def _measure_projection(original):
    @functools.wraps(original)
    def wrapped(self, *args, **kwargs):
        record = _CURRENT.get()
        if record is None or not record["detail"] or self is not _ACTIVE_ATTN.get():
            return original(self, *args, **kwargs)
        started = time.perf_counter_ns()
        result = original(self, *args, **kwargs)
        record["attention_ns"]["input_projection"] += time.perf_counter_ns() - started
        return result
    return wrapped


def _install_moe_hooks(layer):
    if id(layer.mlp) in _HOOKED:
        return
    for name, attr in (
        ("shared_experts", "shared_experts"),
        ("router_projection", "gate"),
        ("routing_topk", "topk"),
        ("routed_experts", "experts"),
    ):
        module = getattr(layer.mlp, attr, None)
        if module is None or not isinstance(module, torch.nn.Module):
            continue

        def pre(_module, _inputs, component=name):
            record = _CURRENT.get()
            if record is not None and record["detail"]:
                record["_moe_starts"][component] = time.perf_counter_ns()

        def post(_module, _inputs, _output, component=name):
            record = _CURRENT.get()
            if record is None or not record["detail"]:
                return
            started = record["_moe_starts"].pop(component, None)
            if started is not None:
                record["moe_ns"][component] += time.perf_counter_ns() - started

        module.register_forward_pre_hook(pre)
        module.register_forward_hook(post)
    _HOOKED.add(id(layer.mlp))


def install():
    sys.path.insert(0, str(ROOT / "research/kda_system/gpu_graph_ab_v2_20261201"))
    import runtime_ab as base
    from sglang.srt.models import kimi_linear as model
    from sglang.srt.layers.linear import RowParallelLinear

    torch.ops.load_library(str(ROOT / ".cache/torch_extensions/kda_graph_sync_profile_20261201/kda_graph_sync_profile_20261201.so"))
    graph = torch.ops.kda_graph_sync_profile
    base.variant = lambda: VARIANTS[_control()["variant"]]
    base_forward = graph.forward

    def operator(*args, **kwargs):
        if kwargs or len(args) != 20 or args[-2] not in (2, 3):
            raise RuntimeError("Three-arm KDA graph expects 20 positional arguments")
        record = _CURRENT.get()
        if record is None:
            return base_forward(*args)
        values = list(args)
        values[-1] = True
        started = time.perf_counter_ns()
        output, times = base_forward(*values)
        record["operator_wall_ms"] += (time.perf_counter_ns() - started) / 1e6
        if times is None or times.numel() != len(PHASES):
            raise RuntimeError("Missing five C++ graph phase clocks")
        record["operator_calls"] += 1
        if record["mode"] == "EXTEND" and int(args[0].size(0)) > 16:
            workers = graph.take_worker_metrics(args[0])
            rows = workers.tolist()
            assert len(rows) == 64 and all(len(row) == 9 for row in rows)
            active = [row for row in rows if row[2] >= 0]
            assert len(active) == 64
            critical = max(active, key=lambda row: row[7])
            record["worker_profile"] = {
                "worker_rows": rows,
                "envelope_ms": float(times.tolist()[3]),
                "loop_max_ms": critical[7],
                "critical_prep_ms": critical[4],
                "critical_consume_ms": critical[5],
                "critical_wait_ms": critical[6],
                "wait_sum_ms": sum(row[6] for row in active),
                "prep_sum_ms": sum(row[4] for row in active),
                "consume_sum_ms": sum(row[5] for row in active),
            }
        for name, value in zip(PHASES, times.tolist()):
            record["operator_phase_ms"][name] += float(value)
        return output, times

    torch.ops.kda_graph_ab_v2.forward = operator
    torch.ops.kda_graph_ab_v2.reserve_forward_workspace = graph.reserve_forward_workspace

    model.KimiDeltaAttention.forward_qkvbfg_fused = _measure_projection(
        model.KimiDeltaAttention.forward_qkvbfg_fused
    )
    model.KimiDeltaAttention.forward_qkvbfg = _measure_projection(
        model.KimiDeltaAttention.forward_qkvbfg
    )

    original_attention = model.KimiDeltaAttention.forward

    @functools.wraps(original_attention)
    def attention(self, *args, **kwargs):
        record = _CURRENT.get()
        if record is None or not record["detail"] or self is not _ACTIVE_ATTN.get():
            return original_attention(self, *args, **kwargs)
        started = time.perf_counter_ns()
        result = original_attention(self, *args, **kwargs)
        record["attention_ns"]["total"] += time.perf_counter_ns() - started
        return result

    model.KimiDeltaAttention.forward = attention
    original_proj = RowParallelLinear.forward

    @functools.wraps(original_proj)
    def projection(self, *args, **kwargs):
        record = _CURRENT.get()
        active = _ACTIVE_ATTN.get()
        if record is None or not record["detail"] or active is None or self is not active.o_proj:
            return original_proj(self, *args, **kwargs)
        started = time.perf_counter_ns()
        result = original_proj(self, *args, **kwargs)
        record["attention_ns"]["output_projection"] += time.perf_counter_ns() - started
        return result

    RowParallelLinear.forward = projection
    original_layer = model.KimiDecoderLayer.forward

    @functools.wraps(original_layer)
    def layer(self, positions, hidden_states, forward_batch, zero_allocator):
        if getattr(self.self_attn, "layer_idx", -1) != SELECTED_LAYER:
            return original_layer(self, positions, hidden_states, forward_batch, zero_allocator)
        control = _control()
        record = {
            "case": control["case"],
            "phase": control["phase"],
            "arm": control.get("arm"),
            "variant": control["variant"],
            "detail": bool(control.get("detail", False)),
            "mode": forward_batch.forward_mode.name,
            "tokens": int(positions.numel()),
            "batch_size": int(forward_batch.batch_size),
            "layer_id": SELECTED_LAYER,
            "operator_calls": 0,
            "operator_wall_ms": 0.0,
            "operator_phase_ms": {name: 0.0 for name in PHASES},
            "layer_ns": {name: 0 for name in (
                "attention_prepare", "attention", "attention_finish",
                "ffn_prepare", "moe", "ffn_finish"
            )},
            "attention_ns": {name: 0 for name in (
                "input_projection", "output_projection", "total"
            )},
            "moe_ns": {name: 0 for name in (
                "shared_experts", "router_projection", "routing_topk", "routed_experts"
            )},
            "_moe_starts": {},
        }
        active_token = _ACTIVE_ATTN.set(self.self_attn)
        record_token = _CURRENT.set(record)
        started = time.perf_counter_ns()
        try:
            if not record["detail"]:
                return original_layer(self, positions, hidden_states, forward_batch, zero_allocator)
            _install_moe_hooks(self)
            for key, action in (
                ("attention_prepare", lambda x: self.attn_boundary.prepare(x, forward_batch)),
                ("attention", lambda x: self.self_attn(
                    hidden_states=x, positions=positions,
                    forward_batch=forward_batch, zero_allocator=zero_allocator)),
                ("attention_finish", lambda x: self.attn_boundary.finish(x, forward_batch)),
                ("ffn_prepare", lambda x: self.ffn_boundary.prepare(x, forward_batch)),
                ("moe", lambda x: self.mlp(x)),
                ("ffn_finish", lambda x: self.ffn_boundary.finish(x, forward_batch)),
            ):
                step = time.perf_counter_ns()
                hidden_states = action(hidden_states)
                record["layer_ns"][key] = time.perf_counter_ns() - step
            return hidden_states
        finally:
            record["layer_ms"] = (time.perf_counter_ns() - started) / 1e6
            _CURRENT.reset(record_token)
            _ACTIVE_ATTN.reset(active_token)
            if record["operator_calls"] != 1 or record["_moe_starts"]:
                raise RuntimeError(f"Unexpected selected-layer trace: {record}")
            record.pop("_moe_starts")
            with TRACE.open("a") as stream:
                stream.write(json.dumps(record, separators=(",", ":")) + "\n")

    model.KimiDecoderLayer.forward = layer
    print("Three-arm KDA layer timing installed: layer=1", flush=True)
