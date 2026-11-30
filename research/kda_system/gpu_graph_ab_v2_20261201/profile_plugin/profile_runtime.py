"""Selected A3B KDA decoder layer timing on top of the unified C++ operator."""
import contextvars
import functools
import json
import os
from pathlib import Path
import time

import torch

ROOT = Path("/workspace")
BASE = ROOT / "research/kda_system/gpu_graph_ab_v2_20261201"
CONTROL = Path(os.environ["AMX_LAYER_PROFILE_CONTROL"])
OUTPUT = Path(os.environ["AMX_LAYER_PROFILE_OUTPUT"])
SELECTED = int(os.environ.get("AMX_LAYER_PROFILE_ID", "1"))
_CURRENT = contextvars.ContextVar("selected_kda_layer_profile", default=None)
_ACTIVE_ATTN = contextvars.ContextVar("selected_kda_attention", default=None)
_HOOKED = set()
PHASES = ("prepare", "short_conv", "gate_beta", "recurrence", "gated_norm",
          "q_norm", "k_norm", "gate_prefix_core", "diagonal",
          "inter_inverse", "recompute", "state_update", "readout")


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
    import runtime_ab as unified
    if unified.SHADOW or unified.CORE != "gpu_graph_ab_v2":
        raise RuntimeError("Layer profile requires GPU-dataflow baseline and shadow disabled")
    unified.install()
    sys.path.insert(0, str(ROOT / "research/kda_system/moe_workspace_20261129"))
    import runtime as moe_runtime
    moe_runtime.install()
    import pool_runtime
    pool = pool_runtime.POOL
    assert pool is not None
    plan = json.loads(
        (ROOT / "research/kda_system/allocator_reuse_20261129/plan.json").read_text()
    )
    max_profile_tokens = int(os.environ.get(
        "AMX_LAYER_PROFILE_MAX_TOKENS", plan["max_prefill_tokens"]
    ))
    assert max_profile_tokens >= plan["max_prefill_tokens"]
    from sglang.srt.models import kimi_linear as model

    original_init = model.KimiLinearForCausalLM.__init__

    @functools.wraps(original_init)
    def init_with_pool(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        assert plan["model"] == "Kimi-Linear-48B-A3B-Instruct"
        assert int(config.hidden_size) == 2304 and int(config.num_hidden_layers) == 27
        assert int(config.n_routed_experts) == 256
        for size, count in plan["startup"]:
            pool.reserve(int(size), int(count))
        assert pool.stats()["cached_bytes"] >= plan["reserved_bytes"]

    model.KimiLinearForCausalLM.__init__ = init_with_pool
    original_pooled_forward = model.KimiLinearForCausalLM.forward

    @functools.wraps(original_pooled_forward)
    def forward_with_pool(self, input_ids, positions, forward_batch, *args, **kwargs):
        if forward_batch.forward_mode.name != "EXTEND":
            return original_pooled_forward(
                self, input_ids, positions, forward_batch, *args, **kwargs
            )
        assert int(input_ids.numel()) <= max_profile_tokens
        before = pool.stats()
        pool.activate()
        try:
            return original_pooled_forward(
                self, input_ids, positions, forward_batch, *args, **kwargs
            )
        finally:
            pool.deactivate()
            record = _CURRENT.get()
            if record is not None:
                record["pool_before"] = before
                record["pool_after"] = pool.stats()

    model.KimiLinearForCausalLM.forward = forward_with_pool
    original_candidate = torch.ops.sgl_moe_workspace.fused_experts_cpu

    def candidate(*args, **kwargs):
        record = _CURRENT.get()
        if record is not None and _ACTIVE_ATTN.get() is not None:
            record["selected_moe_candidate_calls"] += 1
        return original_candidate(*args, **kwargs)

    torch.ops.sgl_moe_workspace.fused_experts_cpu = candidate
    from sglang.srt.layers.linear import RowParallelLinear
    from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
    from sglang.srt.utils import use_intel_amx_backend

    original_moe_cpu = UnquantizedFusedMoEMethod.forward_cpu

    @functools.wraps(original_moe_cpu)
    def moe_cpu(self, layer, dispatch_output):
        record = _CURRENT.get()
        if record is not None and getattr(layer, "layer_id", None) == SELECTED:
            record["moe_cpu_calls"] += 1
        return original_moe_cpu(self, layer, dispatch_output)

    UnquantizedFusedMoEMethod.forward_cpu = moe_cpu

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
    original_operator = torch.ops.kda_graph_ab_v2.forward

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

    torch.ops.kda_graph_ab_v2.forward = operator
    original_reserve = torch.ops.kda_graph_ab_v2.reserve_forward_workspace

    def reserve(*args, **kwargs):
        record = _CURRENT.get()
        started = time.perf_counter_ns()
        capacity = original_reserve(*args, **kwargs)
        if record is not None:
            record["workspace_reserve_ns"] += time.perf_counter_ns() - started
            record["workspace_capacity_bytes"] = int(capacity)
        return capacity

    torch.ops.kda_graph_ab_v2.reserve_forward_workspace = reserve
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
        record["gate_lower_bound"] = self.self_attn.lower_bound
        record["kda_heads"] = int(self.self_attn.local_num_heads)
        experts = self.mlp.experts
        shared = self.mlp.shared_experts
        record["moe_backend"] = {
            "experts_class": type(experts).__name__,
            "experts_quant_method": type(experts.quant_method).__name__,
            "experts_amx": use_intel_amx_backend(experts),
            "experts_w13_dtype": str(experts.w13_weight.dtype),
            "experts_w13_shape": list(experts.w13_weight.shape),
            "experts_w2_dtype": str(experts.w2_weight.dtype),
            "experts_w2_shape": list(experts.w2_weight.shape),
            "shared_gate_up_amx": use_intel_amx_backend(shared.gate_up_proj),
            "shared_down_amx": use_intel_amx_backend(shared.down_proj),
            "router_amx": use_intel_amx_backend(self.mlp.gate),
        }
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
            "variant": control["variant"],
            "layer_id": SELECTED,
            "mode": mode,
            "tokens": int(input_ids.numel()),
            "batch_size": int(forward_batch.batch_size),
            "seq_lens_cpu": cpu_list(getattr(forward_batch, "seq_lens_cpu", None)),
            "extend_seq_lens_cpu": cpu_list(getattr(forward_batch, "extend_seq_lens_cpu", None)),
            "extend_prefix_lens_cpu": cpu_list(getattr(forward_batch, "extend_prefix_lens_cpu", None)),
            "operator_calls": 0,
            "moe_cpu_calls": 0,
            "selected_moe_candidate_calls": 0,
            "pool_before": None,
            "pool_after": None,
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
    print(f"GPU-flow baseline KDA layer profile installed: layer={SELECTED}", flush=True)
