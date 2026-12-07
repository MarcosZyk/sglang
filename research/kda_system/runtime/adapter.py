"""Validated SGLang CPU metadata adapter (TP1, EXTEND/DECODE)."""
import functools
import torch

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



def install(operator):
    from . import fp32_conv
    fp32_conv.install()
    from sglang.srt.models import kimi_linear as model
    original = model.KimiDeltaAttention.forward
    @functools.wraps(original)
    def forward(self, hidden_states, positions, forward_batch, zero_allocator):
        project = self.forward_qkvbfg_fused if self.do_fuse_qkvbfg else self.forward_qkvbfg
        mixed, beta, forget, norm_gate = project(hidden_states)
        args = _arguments(self, forward_batch, mixed, beta, forget, norm_gate)
        output, _ = operator(*args, 3, False)
        return self.o_proj(output)[0]
    model.KimiDeltaAttention.forward = forward
