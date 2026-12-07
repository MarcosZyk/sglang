"""Diagnostic timing for A3B KDA decoder layer 1 with the common final convolution.

Imported as full_revalidation_runtime by the frozen serving plugin. Timers are
opt-in and nested; the analyzer reports disjoint categories by subtraction.
"""
from pathlib import Path
import functools
import json
import os
import time
import torch

CONTROL = Path(os.environ["AMX_DIAG_CONTROL"])
PROFILE = Path(os.environ["AMX_DIAG_PROFILE"])
GEOMETRY = Path(os.environ["AMX_REVALIDATION_GEOMETRY"])
LABELS = {
    "reference_A": ("baseline", "direct"),
    "reference_B": ("baseline", "direct"),
    "core_only": ("optimized", "direct"),
}
geometry = None
context = None
active_layer = None


def metadata(config, input_ids, forward_batch):
    row = dict(
        label=config["label"],
        measurement=config["measurement"],
        mode=int(forward_batch.forward_mode),
        tokens=int(input_ids.numel()),
        batch_size=int(forward_batch.batch_size),
        pid=os.getpid(),
        torch_threads=torch.get_num_threads(),
        layer1_calls=0,
        layer1_ns=0,
        kda_calls=0,
        kda_core_ns=0,
        kda_prepare_ns=0,
        layer1_core_ns=0,
        layer1_prepare_ns=0,
        layer1_core_calls=0,
        conv_dispatch={},
        conv_input_layouts={},
        executed_cores={},
    )
    for key in ("seq_lens_cpu", "extend_seq_lens_cpu", "extend_prefix_lens_cpu"):
        value = getattr(forward_batch, key, None)
        if value is not None:
            row[key] = value.tolist() if hasattr(value, "tolist") else list(value)
    return row


def record_core(line):
    if geometry is not None:
        geometry["kda_calls"] += 1
        geometry["kda_core_ns"] += line["core_ns"]
        geometry["kda_prepare_ns"] += line["preparation_ns"]
        if active_layer == 1:
            geometry["layer1_core_ns"] += line["core_ns"]
            geometry["layer1_prepare_ns"] += line["preparation_ns"]
            geometry["layer1_core_calls"] += 1
        key = (
            f'{line["actual_variant"]}:{line["tokens"]}:'
            f'{line["heads"]}:{line["sequences"]}'
        )
        geometry["executed_cores"][key] = geometry["executed_cores"].get(key, 0) + 1
    if context is not None and active_layer == 1:
        context["layer1_core_ns"] += line["core_ns"]
        context["layer1_prepare_ns"] += line["preparation_ns"]
        context["layer1_core_calls"] += 1


def measured(name, original):
    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        if context is None or active_layer != 1:
            return original(*args, **kwargs)
        start = time.perf_counter_ns()
        try:
            return original(*args, **kwargs)
        finally:
            context[name + "_ns"] = context.get(name + "_ns", 0) + time.perf_counter_ns() - start
            context[name + "_calls"] = context.get(name + "_calls", 0) + 1
    return wrapper


def time_call(name, original, *args, **kwargs):
    start = time.perf_counter_ns()
    try:
        return original(*args, **kwargs)
    finally:
        context[name + "_ns"] = context.get(name + "_ns", 0) + time.perf_counter_ns() - start
        context[name + "_calls"] = context.get(name + "_calls", 0) + 1


def emit_geometry():
    global geometry
    if geometry is not None:
        with GEOMETRY.open("a") as file:
            file.write(json.dumps(geometry, separators=(",", ":")) + "\n")
    geometry = None


def install():
    global geometry, context, active_layer
    import resident_bridge_v3 as bridge
    bridge.install()
    import direct_short_conv_runtime as direct
    direct.install()
    import kda_runtime
    from sglang.srt.models import kimi_linear as model
    from sglang.srt.layers.attention.linear import kda_backend

    kda_backend.causal_conv1d_fn = measured(
        "conv_prefill", kda_backend.causal_conv1d_fn
    )
    kda_backend.causal_conv1d_update = measured(
        "conv_decode", kda_backend.causal_conv1d_update
    )

    delta_init = model.KimiDeltaAttention.__init__

    @functools.wraps(delta_init)
    def instrument_delta(self, *args, **kwargs):
        delta_init(self, *args, **kwargs)
        if self.layer_idx != 1:
            return
        for attr in (
            "fused_qkvbfg_a_proj", "fused_fg_b_proj", "fused_qkvbfg_proj",
            "qkv_proj", "b_proj", "f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj",
        ):
            module = getattr(self, attr, None)
            if module is not None and hasattr(module, "forward"):
                module.forward = measured("proj_" + attr, module.forward)
        self.forward_qkvbfg_fused = measured(
            "qkvbfg", self.forward_qkvbfg_fused
        )
        self.forward_qkvbfg = measured(
            "qkvbfg", self.forward_qkvbfg
        )
        self.attn.forward = measured("radix_attention", self.attn.forward)
        self.o_norm.forward = measured("output_norm", self.o_norm.forward)
        self.o_proj.forward = measured("output_proj", self.o_proj.forward)

    model.KimiDeltaAttention.__init__ = instrument_delta

    moe_init = model.KimiMoE.__init__

    @functools.wraps(moe_init)
    def instrument_moe(self, *args, **kwargs):
        moe_init(self, *args, **kwargs)
        if self.layer_idx != 1:
            return
        for attr, name in (
            ("shared_experts", "moe_shared"),
            ("gate", "moe_gate"),
            ("topk", "moe_topk"),
            ("experts", "moe_routed"),
        ):
            module = getattr(self, attr, None)
            if module is not None and hasattr(module, "forward"):
                module.forward = measured(name, module.forward)

    model.KimiMoE.__init__ = instrument_moe

    original_layer = model.KimiDecoderLayer.forward

    @functools.wraps(original_layer)
    def selected_layer(self, positions, hidden_states, forward_batch, zero_allocator):
        global active_layer
        layer_id = getattr(getattr(self, "self_attn", None), "layer_idx", None)
        if geometry is None or layer_id != 1:
            return original_layer(self, positions, hidden_states, forward_batch, zero_allocator)
        previous = active_layer
        active_layer = 1
        start = time.perf_counter_ns()
        try:
            if context is None:
                return original_layer(self, positions, hidden_states, forward_batch, zero_allocator)
            # Exact stage call order of the pinned KimiDecoderLayer.forward.
            hidden_states = time_call(
                "attn_boundary_prepare", self.attn_boundary.prepare,
                hidden_states, forward_batch
            )
            hidden_states = time_call(
                "self_attn", self.self_attn,
                hidden_states=hidden_states, positions=positions,
                forward_batch=forward_batch, zero_allocator=zero_allocator
            )
            hidden_states = time_call(
                "attn_boundary_finish", self.attn_boundary.finish,
                hidden_states, forward_batch
            )
            hidden_states = time_call(
                "ffn_boundary_prepare", self.ffn_boundary.prepare,
                hidden_states, forward_batch
            )
            hidden_states = time_call("mlp", self.mlp, hidden_states)
            return time_call(
                "ffn_boundary_finish", self.ffn_boundary.finish,
                hidden_states, forward_batch
            )
        finally:
            elapsed = time.perf_counter_ns() - start
            geometry["layer1_ns"] += elapsed
            geometry["layer1_calls"] += 1
            if context is not None:
                context["layer1_ns"] += elapsed
                context["layer1_calls"] += 1
            active_layer = previous

    model.KimiDecoderLayer.forward = selected_layer

    original_model = model.KimiLinearForCausalLM.forward

    @functools.wraps(original_model)
    def outer(self, input_ids, positions, forward_batch, *args, **kwargs):
        global geometry, context
        config = json.loads(CONTROL.read_text())
        core_variant, conv_variant = LABELS[config["label"]]
        kda_runtime.VARIANT = core_variant
        bridge.MODE = "both_cm_adaptive"
        direct.VARIANT = conv_variant
        geometry = metadata(config, input_ids, forward_batch) if config.get("geometry", True) else None
        context = metadata(config, input_ids, forward_batch) if config.get("profile", False) else None
        direct.ACTIVE_COUNTERS = geometry
        try:
            return original_model(self, input_ids, positions, forward_batch, *args, **kwargs)
        finally:
            direct.ACTIVE_COUNTERS = None
            record = context
            context = None
            if record is not None:
                assert record["layer1_calls"] == 1, record
                with PROFILE.open("a") as file:
                    file.write(json.dumps(record, separators=(",", ":")) + "\n")
            emit_geometry()

    model.KimiLinearForCausalLM.forward = outer
    print("A3B layer1 stage profile installed with common W4/v5 convolution", flush=True)
