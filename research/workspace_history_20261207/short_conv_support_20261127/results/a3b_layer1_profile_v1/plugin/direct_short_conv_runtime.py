"""Validated common short-convolution path: direct prefill and fused AVX-512 decode."""
from pathlib import Path
import hashlib
import json
import os
import torch
VARIANT = "reference"
ACTIVE_COUNTERS = None
PACKED = {}
DEBUG = os.environ.get("AMX_SHORT_CONV_DEBUG") == "1"
SEEN = set()
EMPTY_BIAS = torch.empty(0, dtype=torch.float32)
BINARY = Path("/workspace/.cache/torch_extensions/kda_short_conv_20261127/kda_short_conv_20261127.so")
RECEIPT = BINARY.parent / "receipt.json"
DECODE_BINARY = Path("/workspace/.cache/torch_extensions/kda_short_conv_support_v4_20261127/kda_short_conv_support_v4_20261127.so")
DECODE_RECEIPT = DECODE_BINARY.parent / "receipt.json"
INTERLEAVED_BINARY = Path("/workspace/.cache/torch_extensions/kda_short_conv_interleaved_v5_20261127/kda_short_conv_interleaved_v5_20261127.so")
INTERLEAVED_RECEIPT = INTERLEAVED_BINARY.parent / "receipt.json"

def install():
    for binary, receipt_path in ((BINARY, RECEIPT), (DECODE_BINARY, DECODE_RECEIPT),
                                 (INTERLEAVED_BINARY, INTERLEAVED_RECEIPT)):
        receipt = json.loads(receipt_path.read_text())
        source = Path("/workspace") / receipt["source"]
        assert receipt["complete"]
        assert hashlib.sha256(source.read_bytes()).hexdigest() == receipt["source_sha256"]
        assert hashlib.sha256(binary.read_bytes()).hexdigest() == receipt["binary_sha256"]
        torch.ops.load_library(str(binary))
    from sglang.srt.layers.attention.linear import kda_backend
    original_prefill = kda_backend.causal_conv1d_fn
    original_decode = kda_backend.causal_conv1d_update

    def mark(phase, path, x, weight):
        if ACTIVE_COUNTERS is None:
            return
        dispatch = ACTIVE_COUNTERS["conv_dispatch"]
        key = phase + "_" + path
        dispatch[key] = dispatch.get(key, 0) + 1
        layouts = ACTIVE_COUNTERS["conv_input_layouts"]
        layout = f"{phase}:{tuple(x.shape)}:{tuple(x.stride())}:W{weight.shape[-1]}"
        layouts[layout] = layouts.get(layout, 0) + 1

    def packed(weight):
        key = (weight.data_ptr(), tuple(weight.shape), weight.dtype)
        cached = PACKED.get(key)
        if cached is None:
            value = weight.float().T.contiguous()
            PACKED[key] = (weight, value)
            return value
        return cached[1]

    def prefill(x, weight, bias, activation, conv_states, has_initial_state,
                cache_indices, query_start_loc, seq_lens_cpu):
        if DEBUG and VARIANT == "direct" and "prefill_input" not in SEEN:
            print("SHORT_CONV_PREFILL_INPUT", dict(shape=tuple(x.shape),
                  stride=tuple(x.stride()), dtype=str(x.dtype),
                  weight_dtype=str(weight.dtype), state_dtype=str(conv_states.dtype),
                  activation=activation, sequences=cache_indices.numel()), flush=True)
            SEEN.add("prefill_input")
        if (VARIANT != "direct" or x.device.type != "cpu" or
                x.dtype != torch.bfloat16 or weight.dtype != torch.float32 or
                activation != "silu" or x.ndim != 2 or
                x.stride(0) != 1 or x.stride(1) < x.shape[0] or
                conv_states.dtype not in (torch.bfloat16, torch.float32)):
            mark("prefill", "fallback" if VARIANT == "direct" else "reference", x, weight)
            return original_prefill(x, weight, bias, activation, conv_states,
                                    has_initial_state, cache_indices,
                                    query_start_loc, seq_lens_cpu)
        C, T = x.shape
        W = weight.shape[1]
        assert weight.shape == (C, W) and conv_states.shape[1:] == (C, W - 1)
        b = EMPTY_BIAS if bias is None else bias.float().contiguous()
        grain = (1 if x.stride(1) > C and T <= 2048 else
                 max(1, T // min(torch.get_num_threads(), 64)))
        if DEBUG and "prefill" not in SEEN:
            print("SHORT_CONV_DIRECT_PREFILL", dict(channels=C, tokens=T, token_stride=x.stride(1), width=W, sequences=len(cache_indices), grain=grain), flush=True)
            SEEN.add("prefill")
        mark("prefill", "direct", x, weight)
        return torch.ops.kda_short_conv.prefill(
            x, packed(weight), b, conv_states, has_initial_state,
            cache_indices, query_start_loc, grain
        )

    def decode(x, conv_states, weight, bias, activation, conv_state_indices, **kwargs):
        if DEBUG and VARIANT == "direct":
            key = ("decode_input", tuple(x.shape), tuple(x.stride()))
            if key not in SEEN:
                print("SHORT_CONV_DECODE_INPUT", dict(shape=tuple(x.shape),
                      stride=tuple(x.stride()), dtype=str(x.dtype),
                      state_dtype=str(conv_states.dtype)), flush=True)
                SEEN.add(key)
        if (VARIANT != "direct" or kwargs or x.device.type != "cpu" or
                x.dtype != torch.bfloat16 or weight.dtype != torch.float32 or
                activation != "silu" or x.ndim != 2 or
                x.stride(1) != 1 or x.stride(0) < x.shape[1] or
                conv_states.dtype not in (torch.bfloat16, torch.float32)):
            mark("decode", "fallback" if VARIANT == "direct" else "reference", x, weight)
            return original_decode(x, conv_states, weight, bias, activation,
                                   conv_state_indices, **kwargs)
        B, C = x.shape
        W = weight.shape[1]
        assert weight.shape == (C, W) and conv_states.shape[1:] == (C, W - 1)
        b = EMPTY_BIAS if bias is None else bias.float().contiguous()
        if (W == 4 and conv_states.stride(1) == 3 and
                conv_states.stride(2) == 1 and conv_states.stride(0) >= C * 3):
            backend = "interleaved_v5"
            grain = B * C + 1 if B <= 7 else 256
            vector_mode = 1 if conv_states.dtype == torch.bfloat16 else 0
        elif W == 4 and conv_states.stride(1) == 1:
            backend = "channel_v4"
            grain = B * C + 1 if B <= 4 else (64 if B >= 8 else 256)
            vector_mode = 1
        else:
            mark("decode", "fallback", x, weight)
            return original_decode(x, conv_states, weight, bias, activation,
                                   conv_state_indices, **kwargs)
        if DEBUG and ("decode", B, C, backend) not in SEEN:
            print("SHORT_CONV_DIRECT_DECODE", dict(batch=B, channels=C, width=W,
                  grain=grain, vector_mode=vector_mode, backend=backend,
                  state_stride=conv_states.stride()), flush=True)
            SEEN.add(("decode", B, C, backend))
        mark("decode", backend, x, weight)
        if backend == "interleaved_v5":
            return torch.ops.kda_short_conv_v5.decode(
                x, packed(weight), b, conv_states, conv_state_indices,
                grain, vector_mode)
        return torch.ops.kda_short_conv_v4.decode(
            x, packed(weight), b, conv_states, conv_state_indices, grain)

    kda_backend.causal_conv1d_fn = prefill
    kda_backend.causal_conv1d_update = decode
    print("Final short convolution loaded: direct prefill, layout-aware fused decode", flush=True)
