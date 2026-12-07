"""Audit actual projection and MoE CPU dispatch in A3B KDA layer 1."""
from pathlib import Path
import functools
import json
import os
import time
import torch

CONTROL = Path(os.environ["AMX_DIAG_CONTROL"])
PROFILE = Path(os.environ["AMX_DIAG_PROFILE"])
GEOMETRY = Path(os.environ["AMX_REVALIDATION_GEOMETRY"])
AUDIT = Path(os.environ["AMX_KERNEL_AUDIT"])
LABELS = {
    "reference_A": ("baseline", "direct"),
    "reference_B": ("baseline", "direct"),
    "core_only": ("optimized", "direct"),
}
geometry = None
context = None
active_layer = None
audited = set()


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
        layer1_core_calls=0,
        layer1_ns=0,
        layer1_core_ns=0,
        layer1_prepare_ns=0,
        kda_calls=0,
        kda_core_ns=0,
        kda_prepare_ns=0,
        conv_dispatch={},
        conv_input_layouts={},
        executed_cores={},
    )
    for key in ("seq_lens_cpu", "extend_seq_lens_cpu", "extend_prefix_lens_cpu"):
        value = getattr(forward_batch, key, None)
        if value is not None:
            row[key] = value.tolist() if hasattr(value, "tolist") else list(value)
    return row


def describe(module):
    if module is None:
        return None
    row = dict(
        class_name=type(module).__module__ + "." + type(module).__name__,
        use_intel_amx_backend=getattr(module, "use_intel_amx_backend", None),
    )
    method = getattr(module, "quant_method", None)
    if method is not None:
        row["quant_method"] = type(method).__module__ + "." + type(method).__name__
    runner = getattr(module, "runner", None)
    if runner is not None:
        row["runner"] = type(runner).__module__ + "." + type(runner).__name__
        row["runner_backend"] = str(getattr(runner, "runner_backend", None))
    for name in ("weight", "w13_weight", "w2_weight"):
        value = getattr(module, name, None)
        if value is not None:
            row[name] = dict(
                shape=list(value.shape),
                stride=list(value.stride()),
                dtype=str(value.dtype),
                device=str(value.device),
            )
    return row


def model_modules(layer):
    attn = layer.self_attn
    mlp = layer.mlp
    experts = getattr(mlp, "experts", None)
    shared = getattr(mlp, "shared_experts", None)
    names = dict(
        fused_qkvbfg_a_proj=getattr(attn, "fused_qkvbfg_a_proj", None),
        fused_fg_b_proj=getattr(attn, "fused_fg_b_proj", None),
        fused_qkvbfg_proj=getattr(attn, "fused_qkvbfg_proj", None),
        o_proj=getattr(attn, "o_proj", None),
        moe_gate=getattr(mlp, "gate", None),
        moe_topk=getattr(mlp, "topk", None),
        moe_experts=experts,
        moe_shared=shared,
    )
    if shared is not None:
        for name in ("gate_up_proj", "gate_proj", "up_proj", "down_proj"):
            names["moe_shared_" + name] = getattr(shared, name, None)
    return {name: describe(module) for name, module in names.items()}


def record_core(line):
    if geometry is not None:
        geometry["kda_calls"] += 1
        geometry["kda_core_ns"] += line["core_ns"]
        geometry["kda_prepare_ns"] += line["preparation_ns"]
        if active_layer == 1:
            geometry["layer1_core_calls"] += 1
            geometry["layer1_core_ns"] += line["core_ns"]
            geometry["layer1_prepare_ns"] += line["preparation_ns"]
        key = (
            f'{line["actual_variant"]}:{line["tokens"]}:'
            f'{line["heads"]}:{line["sequences"]}'
        )
        geometry["executed_cores"][key] = geometry["executed_cores"].get(key, 0) + 1
    if context is not None and active_layer == 1:
        context["layer1_core_calls"] += 1
        context["layer1_core_ns"] += line["core_ns"]
        context["layer1_prepare_ns"] += line["preparation_ns"]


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
            label = context["label"]
            mode = int(forward_batch.forward_mode)
            key = (label, mode)
            if key in audited or mode not in (1, 2):
                return original_layer(self, positions, hidden_states, forward_batch, zero_allocator)
            audited.add(key)
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
                output = original_layer(
                    self, positions, hidden_states, forward_batch, zero_allocator
                )
            events = [
                dict(name=event.key, calls=event.count,
                     self_cpu_us=event.self_cpu_time_total)
                for event in prof.key_averages()
            ]
            relevant = (
                "weight_packed_linear", "fused_experts_cpu", "bmm",
                "mkldnn", "aten::mm", "aten::addmm", "aten::linear",
                "topk", "convert_weight_packed", "silu", "sigmoid",
            )
            row = dict(
                label=label, measurement=context["measurement"],
                mode=mode, tokens=context["tokens"],
                modules=model_modules(self),
                relevant_operators=[
                    event for event in events
                    if any(token in event["name"] for token in relevant)
                ],
                top_operators=sorted(
                    events, key=lambda event: event["self_cpu_us"], reverse=True
                )[:25],
                all_operator_names=[event["name"] for event in events],
            )
            with AUDIT.open("a") as file:
                file.write(json.dumps(row, separators=(",", ":")) + "\n")
            return output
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
    print("A3B layer1 input-projection/MoE CPU kernel audit installed", flush=True)
