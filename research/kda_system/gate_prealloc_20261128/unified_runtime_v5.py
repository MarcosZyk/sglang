"""SGLang adapter: one C++ call between KDA input and output projections.

Normal serving invokes torch.ops.kda_unified_cpu.forward exactly once per KDA
layer. AMX_UNIFIED_SHADOW=1 enables a temporary staged reference execution for
bitwise validation; it is deliberately excluded from performance measurements.
"""
import contextvars
import functools
import json
import os
from pathlib import Path
import time

import torch

ROOT = Path("/workspace")
TRACE = os.environ.get("AMX_UNIFIED_TRACE")
SHADOW = os.environ.get("AMX_UNIFIED_SHADOW") == "1"
PROFILE = os.environ.get("AMX_UNIFIED_PROFILE") == "1"
CORE = os.environ.get("AMX_UNIFIED_CORE", "optimized")
if CORE not in ("baseline", "optimized"):
    raise ValueError(CORE)
CORE_VARIANT = 1 if CORE == "optimized" else 0
_CURRENT = contextvars.ContextVar("kda_unified_forward", default=None)
_LOADED = False


def load():
    global _LOADED
    if _LOADED:
        return
    assert Path("/.dockerenv").exists(), "KDA operator must run inside Docker"
    for rel in (
        ".cache/torch_extensions/kda_short_conv_20261127/kda_short_conv_20261127.so",
        ".cache/torch_extensions/kda_short_conv_fused_v2_20261128/kda_short_conv_fused_v2_20261128.so",
        ".cache/torch_extensions/kda_gpu_tuned_pad_20261112/kda_gpu_tuned_pad.so",
        ".cache/torch_extensions/kda_cache_20261111/kda_cache.so",
        ".cache/torch_extensions/kda_unified_cpu_v5_20261128/kda_unified_cpu_v5_20261128.so",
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


def _staged_reference(self, forward_batch, mixed_qkv, beta, forget_gate, norm_gate):
    """Validation only: reproduce the existing Python staged path."""
    if not forward_batch.forward_mode.is_decode():
        forget_gate = forget_gate.unflatten(-1, (-1, self.head_dim)).unsqueeze(0)
    core = self.attn(
        forward_batch, mixed_qkv=mixed_qkv, a=forget_gate, b=beta.unsqueeze(0)
    )
    gated = self.o_norm(core, norm_gate.unflatten(-1, (-1, self.head_dim)))
    return gated.squeeze(0).flatten(-2)


def _compare(label, actual, expected, layer, phase):
    if torch.equal(actual, expected):
        return
    delta = (actual.float() - expected.float()).abs()
    raise AssertionError(
        f"Unified KDA {label} differs at layer={layer} phase={phase}: "
        f"shape={tuple(actual.shape)} max_abs={float(delta.max())}"
    )


def install():
    load()
    import sys
    sys.path.insert(0, str(ROOT / "research/kda_system/short_conv_support_20261127/unified_operator_20261128"))
    import fp32_conv
    fp32_conv.install()  # Preserve canonical FP32 depthwise weights at model load.
    if SHADOW:
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        import kda_runtime
        kda_runtime.install()
        kda_runtime.VARIANT = CORE
        import direct_short_conv_runtime as direct
        direct.install()
        direct.VARIANT = "direct"
        from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
        original_norm = FusedRMSNormGated.forward

        def cpu_norm(self, x, g, residual=None, prenorm=False, residual_in_fp32=False):
            if x.device.type != "cpu" or self.activation != "sigmoid":
                return original_norm(self, x, g, residual, prenorm, residual_in_fp32)
            if residual is not None or prenorm or residual_in_fp32:
                raise NotImplementedError("Reference norm supports ordinary inference")
            xf = x.float()
            normalized = xf * (xf.square().mean(-1, keepdim=True) + self.eps).rsqrt()
            if self.weight is not None:
                normalized = normalized * self.weight.float()
            if self.bias is not None:
                normalized = normalized + self.bias.float()
            return (normalized * g.float().sigmoid()).to(x.dtype)

        FusedRMSNormGated.forward = cpu_norm
        import resident_bridge_v3 as bridge
        bridge.install()
        bridge.MODE = "both_cm_adaptive"

    from sglang.srt.models import kimi_linear as model
    original = model.KimiDeltaAttention.forward

    @functools.wraps(original)
    def unified(self, hidden_states, positions, forward_batch, zero_allocator):
        if self.do_fuse_qkvbfg:
            mixed, beta, forget, norm_gate = self.forward_qkvbfg_fused(hidden_states)
        else:
            mixed, beta, forget, norm_gate = self.forward_qkvbfg(hidden_states)
        args = _arguments(self, forward_batch, mixed, beta, forget, norm_gate)
        phase = "decode" if args[-1] else "prefill"
        conv, ssm, idx = args[10], args[11], args[12]

        if SHADOW:
            selected = idx.to(torch.long)
            old_conv = conv.index_select(0, selected).clone()
            old_ssm = ssm.index_select(0, selected).clone()
            reference = _staged_reference(self, forward_batch, mixed, beta, forget, norm_gate)
            ref_conv = conv.index_select(0, selected).clone()
            ref_ssm = ssm.index_select(0, selected).clone()
            conv.index_copy_(0, selected, old_conv)
            ssm.index_copy_(0, selected, old_ssm)

        output, times = torch.ops.kda_unified_cpu_v5.forward(*args, CORE_VARIANT, PROFILE)
        if SHADOW:
            _compare("output", output, reference, self.layer_idx, phase)
            _compare("conv state", conv.index_select(0, selected), ref_conv,
                     self.layer_idx, phase)
            _compare("KDA state", ssm.index_select(0, selected), ref_ssm,
                     self.layer_idx, phase)

        record = _CURRENT.get()
        if record is not None:
            record["operator_calls"] += 1
            record["layer_ids"].append(self.layer_idx)
            if SHADOW:
                record["shadow_checks"] += 1
            if times is not None:
                for i, ms in enumerate(times.tolist()):
                    record["phase_ms"][i] += ms
        return self.o_proj(output)[0]

    model.KimiDeltaAttention.forward = unified
    original_outer = model.KimiLinearForCausalLM.forward

    @functools.wraps(original_outer)
    def outer(self, input_ids, positions, forward_batch, *args, **kwargs):
        record = dict(mode=forward_batch.forward_mode.name, core=CORE,
                      tokens=int(positions.numel()),
                      batch_size=int(forward_batch.batch_size),
                      operator_calls=0, layer_ids=[], shadow_checks=0,
                      workspace_reserve_ms=0.0, workspace_capacity_bytes=0,
                      phase_ms=[0.0] * 5)
        token = _CURRENT.set(record)
        start = time.perf_counter_ns()
        try:
            # Reserve on the forward caller thread before entering the actual
            # model graph. The same workspace is reused by its KDA layers.
            if forward_batch.forward_mode.name == "EXTEND":
                heads = getattr(self, "_kda_norm_workspace_heads", None)
                if heads is None:
                    heads = max((
                        layer.self_attn.local_num_heads
                        for layer in self.model.layers
                        if isinstance(getattr(layer, "self_attn", None),
                                      model.KimiDeltaAttention)
                    ), default=0)
                    self._kda_norm_workspace_heads = heads
                if heads:
                    reserve_start = time.perf_counter_ns()
                    record["workspace_capacity_bytes"] = (
                        torch.ops.kda_unified_cpu_v5.reserve_forward_workspace(
                            positions, int(positions.numel()), int(heads))
                    )
                    record["workspace_reserve_ms"] = (
                        time.perf_counter_ns() - reserve_start) / 1e6
            return original_outer(self, input_ids, positions, forward_batch,
                                  *args, **kwargs)
        finally:
            record["model_ms"] = (time.perf_counter_ns() - start) / 1e6
            _CURRENT.reset(token)
            if TRACE:
                with open(TRACE, "a") as stream:
                    stream.write(json.dumps(record, separators=(",", ":")) + "\n")

    model.KimiLinearForCausalLM.forward = outer
    print(f"KDA unified C++ operator v5 installed (core={CORE}, shadow={SHADOW}, profile={PROFILE})",
          flush=True)
