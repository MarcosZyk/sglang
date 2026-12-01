"""Capture one real A3B layer's raw gate/beta and post-convolution Q/K/V."""
import functools
import os
from pathlib import Path
import runpy
import sys

if os.environ.get("AMX_FUSED_GATE_CAPTURE") == "1":
    runpy.run_path(
        "/workspace/research/kda_system/cooperative_head_20261130/e2e/plugin/sitecustomize.py"
    )
    import torch
    sys.path.insert(0, "/workspace/research/kda_system/gpu_graph_ab_v2_20261201")
    import runtime_ab as base
    from sglang.srt.models import kimi_linear as model

    CAPTURE = Path(os.environ["AMX_FUSED_GATE_CAPTURE_FILE"])
    original_attention = model.KimiDeltaAttention.forward

    @functools.wraps(original_attention)
    def attention(self, hidden_states, positions, forward_batch, zero_allocator):
        if (int(self.layer_idx) != 1 or CAPTURE.exists()
                or forward_batch.forward_mode.name != "EXTEND"
                or int(hidden_states.size(0)) != 4096):
            return original_attention(
                self, hidden_states, positions, forward_batch, zero_allocator)
        if self.do_fuse_qkvbfg:
            mixed, beta, forget, norm_gate = self.forward_qkvbfg_fused(hidden_states)
        else:
            mixed, beta, forget, norm_gate = self.forward_qkvbfg(hidden_states)
        args = base._arguments(self, forward_batch, mixed, beta, forget, norm_gate)
        weight, conv_bias, A_log, dt_bias = args[4:8]
        conv_state, kda_state, idx, cu, prefix = args[10:15]
        T, channels = mixed.shape
        H = channels // (3 * 128)
        transposed = mixed.transpose(0, 1)
        packed = weight.transpose(0, 1).contiguous()
        bias = (conv_bias.to(torch.float32).contiguous() if conv_bias is not None
                else torch.empty(0, dtype=torch.float32))
        initial = prefix.gt(0)
        grain = (1 if transposed.stride(1) > channels and T <= 2048
                 else max(1, T // min(torch.get_num_threads(), 64)))
        initial_conv_state = conv_state.clone()
        copied_conv_state = initial_conv_state.clone()
        qkv = torch.ops.kda_short_conv_fused_v2.prefill(
            transposed, packed, bias, copied_conv_state, initial, idx, cu, grain
        ).transpose(0, 1).contiguous()
        state_before = kda_state.clone()
        result = original_attention(
            self, hidden_states, positions, forward_batch, zero_allocator)
        assert torch.equal(copied_conv_state, conv_state), "Captured convolution differs"
        trace = {
            "q": qkv.narrow(1, 0, H * 128).view(T, H, 128).clone(),
            "k": qkv.narrow(1, H * 128, H * 128).view(T, H, 128).clone(),
            "v": qkv.narrow(1, 2 * H * 128, H * 128).view(T, H, 128).clone(),
            "raw_gate": forget.contiguous().clone(),
            "raw_beta": beta.contiguous().clone(),
            "mixed_qkv": mixed.contiguous().clone(),
            "raw_norm_gate": norm_gate.contiguous().clone(),
            "conv_weight": weight.contiguous().clone(),
            "conv_bias": conv_bias.contiguous().clone() if conv_bias is not None else None,
            "norm_weight": args[8].contiguous().clone() if args[8] is not None else None,
            "norm_bias": args[9].contiguous().clone() if args[9] is not None else None,
            "initial_conv_state": initial_conv_state,
            "prefix": prefix.contiguous().clone(),
            "norm_eps": float(args[16]),
            "A_log": A_log.contiguous().clone(),
            "dt_bias": dt_bias.contiguous().clone(),
            "initial_state": state_before,
            "idx": idx.to(torch.int32).contiguous(),
            "cu": cu.to(torch.int32).contiguous(),
            "lower_bound": float(args[15]),
            "layer_idx": int(self.layer_idx),
            "tokens": int(T),
            "heads": int(H),
        }
        CAPTURE.parent.mkdir(parents=True, exist_ok=True)
        torch.save(trace, CAPTURE)
        print(f"FUSED_GATE_CAPTURE_COMPLETE {CAPTURE}", flush=True)
        return result

    model.KimiDeltaAttention.forward = attention
    print("Fused gate capture plugin installed at attention boundary", flush=True)
