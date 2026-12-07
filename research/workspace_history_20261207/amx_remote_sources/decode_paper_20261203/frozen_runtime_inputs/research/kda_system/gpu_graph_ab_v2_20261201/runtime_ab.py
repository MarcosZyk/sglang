"""SGLang adapter for the GPU-aligned A3B CPU baseline.

One C++ KDA operator call per KDA layer. Experiments load this exact module.
"""
import contextvars
import functools
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path("/workspace")
CORE = "gpu_graph_ab_v2"
CONTROL = Path(os.environ["AMX_KDA_AB_CONTROL"])
_VARIANT = contextvars.ContextVar("kda_ab_variant", default=0)

def variant():
    return _VARIANT.get()
SHADOW = False
_LOADED = False


def load():
    global _LOADED
    if _LOADED:
        return
    assert Path("/.dockerenv").exists()
    for rel in (
        ".cache/torch_extensions/kda_short_conv_20261127/kda_short_conv_20261127.so",
        ".cache/torch_extensions/kda_short_conv_fused_v2_20261128/kda_short_conv_fused_v2_20261128.so",
        ".cache/torch_extensions/kda_gpu_port_v7_20261201/kda_gpu_port_v7.so",
        ".cache/torch_extensions/kda_cache_vecnorm_20261201/kda_cache_vecnorm.so",
        ".cache/torch_extensions/kda_graph_ab_v2_20261201/kda_graph_ab_v2_20261201.so",
    ):
        torch.ops.load_library(str(ROOT / rel))
    _LOADED = True


def _linear_backend():
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend

    backend = get_attn_backend()
    linear = getattr(backend, "linear_attn_backend", backend)
    if not isinstance(linear, KDAAttnBackend):
        raise RuntimeError(f"Expected KDA backend, got {type(linear).__name__}")
    return linear


def _arguments(self, forward_batch, mixed_qkv, beta, forget_gate, norm_gate):
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    mode = forward_batch.forward_mode
    decode = mode.is_decode()
    if mode not in (ForwardMode.EXTEND, ForwardMode.DECODE):
        raise NotImplementedError(f"Unsupported KDA forward mode: {mode}")
    if forward_batch.spec_info is not None:
        raise NotImplementedError("Speculative KDA execution requires explicit state support")
    if self.head_dim != 128 or self.head_v_dim != 128 or self.attn.activation != "silu":
        raise NotImplementedError("Unified operator currently supports symmetric D=128 and SiLU")
    if self.o_norm.activation != "sigmoid":
        raise NotImplementedError("Unified operator currently supports sigmoid gated RMSNorm")

    linear = _linear_backend()
    fm = linear.forward_metadata
    if linear.prefill_graph_metadata is not None:
        raise NotImplementedError("Prefill graph metadata is not supported")
    if fm.has_mamba_track_mask or forward_batch.mamba_track_mask is not None:
        raise NotImplementedError("Mamba state tracking requires snapshots")
    if linear.accept_lens_pool is not None:
        raise NotImplementedError("Fused accept state staging is not supported")
    if any(getattr(fm, name, None) is not None for name in
           ("replayssm_write_pos", "replayssm_force_flush")):
        raise NotImplementedError("ReplaySSM is not supported")
    cache = linear.req_to_token_pool.mamba2_layer_cache(self.layer_idx)
    if any(getattr(cache, name, None) is not None for name in
           ("replayssm_d", "replayssm_k", "replayssm_g")):
        raise NotImplementedError("ReplaySSM cache is not supported")

    idx = fm.mamba_cache_indices
    cu = fm.query_start_loc
    if idx.device.type != "cpu" or cu.device.type != "cpu":
        raise NotImplementedError("CPU metadata required")
    if idx.numel() + 1 != cu.numel() or bool((idx < 0).any()):
        raise NotImplementedError("Packed or inactive KDA cache slots are not supported")
    if int(cu[-1]) != mixed_qkv.shape[0]:
        raise NotImplementedError("Physical token padding is not supported")
    logical = fm.logical_num_tokens
    if logical is not None and int(logical) != mixed_qkv.shape[0]:
        raise NotImplementedError("Logical/physical token mismatch")
    if decode:
        if idx.numel() != mixed_qkv.shape[0]:
            raise NotImplementedError("Decode requires one token per request")
        prefix = idx  # Ignored by the C++ decode stage.
    else:
        prefix = forward_batch.extend_prefix_lens
        if prefix is None or prefix.numel() != idx.numel():
            raise RuntimeError("Missing extend prefix lengths")
        if prefix.device.type != "cpu":
            raise NotImplementedError("CPU prefix lengths required")

    conv = cache.conv[0].transpose(-1, -2)
    return (
        mixed_qkv, forget_gate, beta, norm_gate,
        self.attn.conv_weights, self.attn.bias, self.A_log, self.dt_bias,
        self.o_norm.weight, self.o_norm.bias, conv, cache.temporal,
        idx, cu, prefix,
        float("nan") if self.lower_bound is None else float(self.lower_bound),
        float(self.o_norm.eps), decode,
    )



def install():
    load()
    sys.path.insert(
        0, str(ROOT / "research/kda_system/short_conv_support_20261127/unified_operator_20261128")
    )
    import fp32_conv
    fp32_conv.install()

    from sglang.srt.models import kimi_linear as model
    original = model.KimiDeltaAttention.forward

    @functools.wraps(original)
    def unified(self, hidden_states, positions, forward_batch, zero_allocator):
        if self.do_fuse_qkvbfg:
            mixed, beta, forget, norm_gate = self.forward_qkvbfg_fused(hidden_states)
        else:
            mixed, beta, forget, norm_gate = self.forward_qkvbfg(hidden_states)
        args = _arguments(self, forward_batch, mixed, beta, forget, norm_gate)
        output, _ = torch.ops.kda_graph_ab_v2.forward(*args, variant(), False)
        return self.o_proj(output)[0]

    model.KimiDeltaAttention.forward = unified
    original_outer = model.KimiLinearForCausalLM.forward

    @functools.wraps(original_outer)
    def outer(self, input_ids, positions, forward_batch, *args, **kwargs):
        selected = json.loads(CONTROL.read_text())["variant"]
        if selected not in ("baseline", "amx"):
            raise ValueError(f"Invalid KDA variant: {selected}")
        token = _VARIANT.set(0 if selected == "baseline" else 1)
        try:
            return reserved_forward(self, input_ids, positions, forward_batch,
                                    *args, **kwargs)
        finally:
            _VARIANT.reset(token)

    def reserved_forward(self, input_ids, positions, forward_batch, *args, **kwargs):
        if forward_batch.forward_mode.name == "EXTEND":
            heads = getattr(self, "_kda_norm_workspace_heads", None)
            if heads is None:
                heads = max((
                    layer.self_attn.local_num_heads
                    for layer in self.model.layers
                    if isinstance(getattr(layer, "self_attn", None), model.KimiDeltaAttention)
                ), default=0)
                self._kda_norm_workspace_heads = heads
            if heads:
                torch.ops.kda_graph_ab_v2.reserve_forward_workspace(
                    positions, int(positions.numel()), int(heads)
                )
        return original_outer(self, input_ids, positions, forward_batch, *args, **kwargs)

    model.KimiLinearForCausalLM.forward = outer
    print("KDA GPU-flow vs AMX graph A/B installed", flush=True)
