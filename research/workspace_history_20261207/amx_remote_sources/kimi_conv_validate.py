"""Independent recurrence tests for the FP32 convolution compatibility bridge."""
from pathlib import Path
import json, sys, torch
assert Path('/.dockerenv').exists()
sys.path.insert(0, '/workspace/research/kda_system/kimi_cpu_plugin')
import fp32_conv

torch.set_num_threads(4)
torch.manual_seed(4711)
rows = []
for D in [32, 12288]:
 for lengths in [[1, 2], [7, 19], [32, 65]]:
  for initial in [False, True]:
   W = 4; T = sum(lengths); ids = torch.tensor([2, 0], dtype=torch.int32)
   cu = torch.tensor([0, lengths[0], T], dtype=torch.int32)
   raw = torch.randn(T, D, dtype=torch.bfloat16); x = raw.T
   w = torch.randn(D, W); bias = torch.randn(D)
   # SGLang's width-major physical storage viewed as [slots, channels, width].
   states = torch.randn(3, W - 1, D, dtype=torch.bfloat16).transpose(-1, -2)
   refstates = states.clone(); expected = torch.empty_like(x)
   for n, slot in enumerate(ids.tolist()):
    if not initial: refstates[slot].zero_()
    for t in range(cu[n], cu[n + 1]):
     window = torch.cat((refstates[slot].float(), x[:, t:t + 1].float()), -1)
     expected[:, t] = torch.nn.functional.silu((window * w).sum(-1) + bias).to(x.dtype)
     refstates[slot].copy_(window[:, 1:])
   output = fp32_conv.prefill(x, w, bias, 'silu', states, torch.tensor([initial] * 2), ids, cu, lengths)
   torch.testing.assert_close(output.float(), expected.float(), atol=0.03125, rtol=0.01)
   torch.testing.assert_close(states, refstates, atol=0, rtol=0)
   for t in range(4):
    token = torch.randn(2, D, dtype=torch.bfloat16); refout = []
    for n, slot in enumerate(ids.tolist()):
     window = torch.cat((refstates[slot].float(), token[n].float().unsqueeze(-1)), -1)
     refout.append(torch.nn.functional.silu((window * w).sum(-1) + bias).to(token.dtype))
     refstates[slot].copy_(window[:, 1:])
    actual = fp32_conv.decode(token, states, w, bias, 'silu', ids)
    torch.testing.assert_close(actual, torch.stack(refout), atol=0, rtol=0)
    torch.testing.assert_close(states, refstates, atol=0, rtol=0)
   rows.append(dict(channels=D, lengths=lengths, initial=initial,
                    prefill_max_abs=float((output - expected).abs().max()), decode_exact=True, state_exact=True))
report = dict(complete=True, cases=rows, scope='FP32 convolution bridge only; independent token recurrence, ragged requests, prefix continuation, strided states and native Kimi channel count')
Path('/workspace/reports/kimi_linear_e2e/conv_validation.json').write_text(json.dumps(report, indent=2) + '\n')
print('PASS', len(rows), 'prefill cases plus', len(rows) * 4, 'decode/state transitions')
