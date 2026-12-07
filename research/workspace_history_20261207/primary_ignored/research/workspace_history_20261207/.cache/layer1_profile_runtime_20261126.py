"""In-situ prefill layer1 timing, isolated from the frozen serving campaign.

Copied as full_revalidation_runtime.py into a diagnostic plugin directory.
Same CPU bridge and KDA variants as the published serving experiment.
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
geometry = None
context = None
active_layer = None
LABELS = {
    "fixed_A": ("baseline", "both_cm_adaptive"),
    "fixed_B": ("baseline", "both_cm_adaptive"),
    "fixed_optimized": ("optimized", "both_cm_adaptive"),
}

def record_core(line):
    if geometry is not None:
        geometry["kda_calls"] += 1
        geometry["kda_core_ns"] += line["core_ns"]
        geometry["kda_prepare_ns"] += line["preparation_ns"]
        if active_layer == 1:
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

def measured(name, original):
    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        if context is None or active_layer != 1:
            return original(*args, **kwargs)
        start = time.perf_counter_ns()
        try:
            return original(*args, **kwargs)
        finally:
            key = "layer1_" + name + "_ns"
            context[key] = context.get(key, 0) + time.perf_counter_ns() - start
    return wrapper

def metadata(config, input_ids, forward_batch):
    item = dict(
        label=config["label"],
        measurement=config["measurement"],
        mode=int(forward_batch.forward_mode),
        tokens=int(input_ids.numel()),
        batch_size=int(forward_batch.batch_size),
        pid=os.getpid(),
        torch_threads=torch.get_num_threads(),
        kda_calls=0,
        kda_core_ns=0,
        kda_prepare_ns=0,
        layer1_ns=0,
        layer1_calls=0,
        layer1_core_ns=0,
        layer1_prepare_ns=0,
        executed_cores={},
    )
    for key in ("seq_lens_cpu", "extend_seq_lens_cpu", "extend_prefix_lens_cpu"):
        value = getattr(forward_batch, key, None)
        if value is not None:
            item[key] = value.tolist() if hasattr(value, "tolist") else list(value)
    return item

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
    import kda_runtime
    from sglang.srt.models import kimi_linear as model
    from sglang.srt.layers.attention.linear import kda_backend
    from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated

    kda_backend.causal_conv1d_fn = measured(
        "conv_prefill", kda_backend.causal_conv1d_fn
    )
    kda_backend.causal_conv1d_update = measured(
        "conv_decode", kda_backend.causal_conv1d_update
    )
    FusedRMSNormGated.forward = measured(
        "o_norm", FusedRMSNormGated.forward
    )

    delta_init = model.KimiDeltaAttention.__init__
    @functools.wraps(delta_init)
    def wrap_delta_init(self, *args, **kwargs):
        delta_init(self, *args, **kwargs)
        attrs = (
            "fused_qkvbfg_a_proj", "fused_fg_b_proj", "fused_qkvbfg_proj",
            "qkv_proj", "q_proj", "k_proj", "v_proj",
            "b_proj", "beta_proj", "f_a_proj", "f_b_proj",
            "g_a_proj", "g_b_proj", "f_proj", "g_proj", "o_proj",
        )
        for attr in attrs:
            module = getattr(self, attr, None)
            if module is not None and hasattr(module, "forward"):
                module.forward = measured(attr, module.forward)
    model.KimiDeltaAttention.__init__ = wrap_delta_init

    moe_init = model.KimiMoE.__init__
    @functools.wraps(moe_init)
    def wrap_moe_init(self, *args, **kwargs):
        moe_init(self, *args, **kwargs)
        for attr, name in (
            ("gate", "moe_router"),
            ("topk", "moe_topk"),
            ("experts", "moe_routed"),
            ("shared_experts", "moe_shared"),
        ):
            module = getattr(self, attr, None)
            if module is not None and hasattr(module, "forward"):
                module.forward = measured(name, module.forward)
    model.KimiMoE.__init__ = wrap_moe_init

    model.KimiDeltaAttention.forward = measured(
        "kda_attention", model.KimiDeltaAttention.forward
    )
    model.KimiMoE.forward = measured("moe", model.KimiMoE.forward)

    layer_forward = model.KimiDecoderLayer.forward
    @functools.wraps(layer_forward)
    def selected_layer(self, *args, **kwargs):
        global active_layer
        layer_id = getattr(getattr(self, "self_attn", None), "layer_idx", None)
        if geometry is None or layer_id != 1:
            return layer_forward(self, *args, **kwargs)
        previous = active_layer
        active_layer = 1
        start = time.perf_counter_ns()
        try:
            return layer_forward(self, *args, **kwargs)
        finally:
            elapsed = time.perf_counter_ns() - start
            geometry["layer1_ns"] += elapsed
            geometry["layer1_calls"] += 1
            if context is not None:
                context["layer1_ns"] += elapsed
                context["layer1_calls"] += 1
            active_layer = previous
    model.KimiDecoderLayer.forward = selected_layer

    model_forward = model.KimiLinearForCausalLM.forward
    @functools.wraps(model_forward)
    def outer(self, input_ids, positions, forward_batch, *args, **kwargs):
        global context, geometry
        config = json.loads(CONTROL.read_text())
        variant, bridge.MODE = LABELS[config["label"]]
        kda_runtime.VARIANT = variant
        geometry = metadata(config, input_ids, forward_batch) if config.get("geometry", True) else None
        is_prefill = int(forward_batch.forward_mode) == 1
        context = (
            dict(
                metadata(config, input_ids, forward_batch),
                layer1_core_calls=0,
                layer1_core_ns=0,
                layer1_prepare_ns=0,
            )
            if config.get("profile", False) and is_prefill else None
        )
        try:
            return model_forward(self, input_ids, positions, forward_batch, *args, **kwargs)
        finally:
            record = context
            context = None
            if record is not None:
                with PROFILE.open("a") as file:
                    file.write(json.dumps(record, separators=(",", ":")) + "\n")
            emit_geometry()
    model.KimiLinearForCausalLM.forward = outer
    print("AMX selected-layer prefill timing installed; decode stage timing OFF", flush=True)
