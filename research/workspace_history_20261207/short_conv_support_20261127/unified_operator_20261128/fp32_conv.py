"""CPU compatibility for Kimi's canonical FP32 depthwise convolution weights.

This is a correctness bridge, not an optimized research kernel. Preserve weight
precision and persistent window contents; use native Torch FP32 grouped conv.
Only ordinary extend/decode, without padding, snapshots, or speculation.
"""
import torch
import torch.nn.functional as F


def _indices(indices, count):
    ids = indices.to(torch.int64)
    if ids.ndim != 1 or ids.numel() != count or (ids < 0).any():
        raise NotImplementedError('Only ordinary CPU requests with nonnegative slots')
    if ids.unique().numel() != count:
        raise ValueError('Distinct committed convolution slots required')
    return ids


def prefill(x, weight, bias, activation, conv_states, has_initial_state,
            cache_indices, query_start_loc, seq_lens_cpu):
    from sgl_kernel.mamba import causal_conv1d_fn_cpu
    if weight.dtype != torch.float32:
        return causal_conv1d_fn_cpu(x, weight, bias, activation, conv_states,
                                   has_initial_state, cache_indices,
                                   query_start_loc, seq_lens_cpu)
    if x.device.type != 'cpu' or activation not in ('silu', None):
        raise NotImplementedError('CPU SiLU/identity convolution only')
    channels, width = weight.shape
    assert x.shape[0] == channels and conv_states.shape[1:] == (channels, width - 1)
    starts = query_start_loc.tolist()
    ids = _indices(cache_indices, len(starts) - 1)
    assert starts[0] == 0 and starts[-1] == x.shape[1]
    result = torch.empty_like(x)
    for n, slot in enumerate(ids.tolist()):
        start, end = starts[n:n + 2]
        if end <= start:
            raise ValueError('Nonempty sequence required')
        history = (conv_states[slot].float() if bool(has_initial_state[n])
                   else torch.zeros(channels, width - 1))
        extended = torch.cat((history, x[:, start:end].float()), dim=1)
        output = F.conv1d(extended.unsqueeze(0), weight.unsqueeze(1),
                          bias=None if bias is None else bias.float(),
                          groups=channels).squeeze(0)
        if activation == 'silu':
            output = F.silu(output)
        result[:, start:end] = output.to(x.dtype)
        conv_states[slot].copy_(extended[:, -(width - 1):])
    return result


def decode(x, conv_states, weight, bias, activation, conv_state_indices, **kwargs):
    from sgl_kernel.mamba import causal_conv1d_update_cpu
    if kwargs:
        raise NotImplementedError('CPU convolution snapshots/speculation unsupported')
    if weight.dtype != torch.float32:
        return causal_conv1d_update_cpu(x, conv_states, weight, bias,
                                       activation, conv_state_indices)
    if x.device.type != 'cpu' or x.ndim != 2 or activation not in ('silu', None):
        raise NotImplementedError('Ordinary one-token-per-request CPU decode only')
    ids = _indices(conv_state_indices, x.shape[0])
    channels, width = weight.shape
    assert x.shape[1] == channels and conv_states.shape[1:] == (channels, width - 1)
    windows = torch.cat((conv_states[ids].float(), x.float().unsqueeze(-1)), dim=-1)
    output = (windows * weight.unsqueeze(0)).sum(-1)
    if bias is not None:
        output = output + bias.float()
    if activation == 'silu':
        output = F.silu(output)
    conv_states[ids] = windows[:, :, 1:].to(conv_states.dtype)
    return output.to(x.dtype)


def install():
    from sglang.srt.layers import amx_utils
    from sglang.srt.layers.attention.linear import kda_backend
    original = amx_utils.amx_process_weight_after_loading

    def preserve_fp32_conv(weight, is_conv=False):
        if is_conv and weight.device.type == 'cpu' and weight.dtype == torch.float32:
            return weight.view(-1, weight.size(-1))
        return original(weight, is_conv)

    amx_utils.amx_process_weight_after_loading = preserve_fp32_conv
    kda_backend.causal_conv1d_fn = prefill
    kda_backend.causal_conv1d_update = decode
