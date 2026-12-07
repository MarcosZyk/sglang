"""Selected A3B KDA decoder layer timing on top of the unified C++ operator."""
import contextvars
import functools
import json
import os
from pathlib import Path
import time

import torch

ROOT = Path("/workspace")
BASE = ROOT / "research/kda_system/gated_norm_prealloc_20261128"
CONTROL = Path(os.environ["AMX_LAYER_PROFILE_CONTROL"])
OUTPUT = Path(os.environ["AMX_LAYER_PROFILE_OUTPUT"])
SELECTED = int(os.environ.get("AMX_LAYER_PROFILE_ID", "1"))
_CURRENT = contextvars.ContextVar("selected_kda_layer_profile", default=None)
_ACTIVE_ATTN = contextvars.ContextVar("selected_kda_attention", default=None)
_HOOKED = set()
PHASES = ("prepare", "short_conv", "gate_beta", "recurrence", "gated_norm")


def _measure_projection(original):
    @functools.wraps(original)
    def wrapped(self, *args, **kwargs):
        record = _CURRENT.get()
        if record is None or self is not _ACTIVE_ATTN.get():
            return original(self, *args, **kwargs)
        start = time.perf_counter_ns()
        result = original(self, *args, **kwargs)
        record["attention_ns"]["input_projection"] += time.perf_counter_ns() - start
        return result
    return wrapped


def _measure_moe(self):
    """Hooks on this one layer's MoE modules; no hook runs on other layers."""
    key = id(self.mlp)
    if key in _HOOKED:
        return
    for name, attr in (
        ("shared_experts", "shared_experts"),
        ("router_projection", "gate"),
        ("routing_topk", "topk"),
        ("routed_experts", "experts"),
    ):
        module = getattr(self.mlp, attr, None)
        if module is None or not isinstance(module, torch.nn.Module):
            continue

        def pre(_module, _inputs, component=name):
            record = _CURRENT.get()
            if record is not None and _ACTIVE_ATTN.get() is self.self_attn:
                record["_moe_starts"][component] = time.perf_counter_ns()

        def post(_module, _inputs, _output, component=name):
            record = _CURRENT.get()
            if record is None:
                return
            started = record["_moe_starts"].pop(component, None)
            if started is not None:
                record["moe_ns"][component] += time.perf_counter_ns() - started

        module.register_forward_pre_hook(pre)
        module.register_forward_hook(post)
    _HOOKED.add(key)


def install():
    import sys
    sys.path.insert(0, str(BASE))
    import unified_runtime_v3 as unified
    if unified.SHADOW or unified.CORE != "optimized":
        raise RuntimeError("Layer profile requires optimized core and shadow disabled")
    unified.install()
    from sglang.srt.models import kimi_linear as model
    from sglang.srt.layers.linear import RowParallelLinear

    model.KimiDeltaAttention.forward_qkvbfg_fused = _measure_projection(
        model.KimiDeltaAttention.forward_qkvbfg_fused
    )
    model.KimiDeltaAttention.forward_qkvbfg = _measure_projection(
        model.KimiDeltaAttention.forward_qkvbfg
    )
    original_arguments = unified._arguments

    def arguments(self, *args, **kwargs):
        record = _CURRENT.get()
        if record is None or self is not _ACTIVE_ATTN.get():
            return original_arguments(self, *args, **kwargs)
        start = time.perf_counter_ns()
        result = original_arguments(self, *args, **kwargs)
        record["attention_ns"]["metadata"] += time.perf_counter_ns() - start
        return result

    unified._arguments = arguments
    original_operator = torch.ops.kda_unified_cpu_v3.forward

    def operator(*args, **kwargs):
        record = _CURRENT.get()
        if record is None or _ACTIVE_ATTN.get() is None:
            return original_operator(*args, **kwargs)
        values = list(args)
        if kwargs:
            raise RuntimeError("Selected operator instrumentation expects positional args")
        if len(values) != 20:
            raise RuntimeError(f"Unexpected unified operator arity: {len(values)}")
        values[-1] = True  # Profile only the selected layer, not the other 19.
        start = time.perf_counter_ns()
        output, times = original_operator(*values)
        record["attention_ns"]["operator_wall"] += time.perf_counter_ns() - start
        if times is None:
            raise RuntimeError("C++ phase clock was not returned")
        record["operator_calls"] += 1
        for phase, ms in zip(PHASES, times.tolist()):
            record["operator_phase_ms"][phase] += float(ms)
        return output, times

    torch.ops.kda_unified_cpu_v3.forward = operator
    original_reserve = torch.ops.kda_unified_cpu_v3.reserve_norm_workspace

    def reserve(*args, **kwargs):
        record = _CURRENT.get()
        started = time.perf_counter_ns()
        capacity = original_reserve(*args, **kwargs)
        if record is not None:
            record["workspace_reserve_ns"] += time.perf_counter_ns() - started
            record["workspace_capacity_bytes"] = int(capacity)
        return capacity

    torch.ops.kda_unified_cpu_v3.reserve_norm_workspace = reserve
    original_output_projection = RowParallelLinear.forward

    @functools.wraps(original_output_projection)
    def output_projection(self, *args, **kwargs):
        record = _CURRENT.get()
        attention = _ACTIVE_ATTN.get()
        if record is None or attention is None or self is not attention.o_proj:
            return original_output_projection(self, *args, **kwargs)
        start = time.perf_counter_ns()
        result = original_output_projection(self, *args, **kwargs)
        record["attention_ns"]["output_projection"] += time.perf_counter_ns() - start
        return result

    RowParallelLinear.forward = output_projection
    original_attention = model.KimiDeltaAttention.forward

    @functools.wraps(original_attention)
    def attention(self, *args, **kwargs):
        record = _CURRENT.get()
        if record is None or self is not _ACTIVE_ATTN.get():
            return original_attention(self, *args, **kwargs)
        start = time.perf_counter_ns()
        result = original_attention(self, *args, **kwargs)
        record["attention_ns"]["total"] += time.perf_counter_ns() - start
        return result

    model.KimiDeltaAttention.forward = attention
    original_layer = model.KimiDecoderLayer.forward

    @functools.wraps(original_layer)
    def layer(self, positions, hidden_states, forward_batch, zero_allocator):
        if self.self_attn.__class__ is not model.KimiDeltaAttention or self.self_attn.layer_idx != SELECTED:
            return original_layer(self, positions, hidden_states, forward_batch, zero_allocator)
        record = _CURRENT.get()
        if record is None:
            return original_layer(self, positions, hidden_states, forward_batch, zero_allocator)
        _measure_moe(self)
        token = _ACTIVE_ATTN.set(self.self_attn)
        started = time.perf_counter_ns()
        try:
            t = time.perf_counter_ns()
            hidden_states = self.attn_boundary.prepare(hidden_states, forward_batch)
            record["layer_ns"]["attention_prepare"] = time.perf_counter_ns() - t

            t = time.perf_counter_ns()
            hidden_states = self.self_attn(
                hidden_states=hidden_states, positions=positions,
                forward_batch=forward_batch, zero_allocator=zero_allocator
            )
            record["layer_ns"]["attention"] = time.perf_counter_ns() - t

            t = time.perf_counter_ns()
            hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
            record["layer_ns"]["attention_finish"] = time.perf_counter_ns() - t

            t = time.perf_counter_ns()
            hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)
            record["layer_ns"]["ffn_prepare"] = time.perf_counter_ns() - t

            t = time.perf_counter_ns()
            hidden_states = self.mlp(hidden_states)
            record["layer_ns"]["moe"] = time.perf_counter_ns() - t

            t = time.perf_counter_ns()
            hidden_states = self.ffn_boundary.finish(hidden_states, forward_batch)
            record["layer_ns"]["ffn_finish"] = time.perf_counter_ns() - t
            return hidden_states
        finally:
            record["layer_ns"]["total"] = time.perf_counter_ns() - started
            _ACTIVE_ATTN.reset(token)

    model.KimiDecoderLayer.forward = layer
    original_model = model.KimiLinearForCausalLM.forward

    def cpu_list(value):
        if value is None:
            return None
        return value.tolist() if hasattr(value, "tolist") else list(value)

    @functools.wraps(original_model)
    def outer(self, input_ids, positions, forward_batch, *args, **kwargs):
        control = json.loads(CONTROL.read_text())
        mode = forward_batch.forward_mode.name
        if mode != "EXTEND":
            return original_model(self, input_ids, positions, forward_batch, *args, **kwargs)
        record = {
            "control": control,
            "layer_id": SELECTED,
            "mode": mode,
            "tokens": int(input_ids.numel()),
            "batch_size": int(forward_batch.batch_size),
            "seq_lens_cpu": cpu_list(getattr(forward_batch, "seq_lens_cpu", None)),
            "extend_seq_lens_cpu": cpu_list(getattr(forward_batch, "extend_seq_lens_cpu", None)),
            "extend_prefix_lens_cpu": cpu_list(getattr(forward_batch, "extend_prefix_lens_cpu", None)),
            "operator_calls": 0,
            "workspace_reserve_ns": 0,
            "workspace_capacity_bytes": 0,
            "layer_ns": {name: 0 for name in (
                "attention_prepare", "attention", "attention_finish",
                "ffn_prepare", "moe", "ffn_finish", "total")},
            "attention_ns": {name: 0 for name in (
                "input_projection", "metadata", "operator_wall",
                "output_projection", "total")},
            "operator_phase_ms": {name: 0.0 for name in PHASES},
            "moe_ns": {name: 0 for name in (
                "shared_experts", "router_projection", "routing_topk", "routed_experts")},
            "_moe_starts": {},
        }
        token = _CURRENT.set(record)
        started = time.perf_counter_ns()
        try:
            return original_model(self, input_ids, positions, forward_batch, *args, **kwargs)
        finally:
            record["model_wall_ns"] = time.perf_counter_ns() - started
            _CURRENT.reset(token)
            assert not record.pop("_moe_starts")
            if record["operator_calls"] != 1:
                raise RuntimeError(f"Selected KDA layer had {record['operator_calls']} operator calls")
            with OUTPUT.open("a") as stream:
                stream.write(json.dumps(record, separators=(",", ":")) + "\n")

    model.KimiLinearForCausalLM.forward = outer
    print(f"Unified KDA layer profile installed: layer={SELECTED}", flush=True)
