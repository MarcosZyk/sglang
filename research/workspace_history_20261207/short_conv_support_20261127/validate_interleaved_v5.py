"""Semantic validation of fused decode with actual [slots,C,3] convolution state layout."""
from pathlib import Path
import hashlib
import json
import random
import sys

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
REPORT = ROOT / "reports/kda_system/short_conv_support_20261127"
OUT = REPORT / "validate_interleaved_v5.json"
assert not OUT.exists()
REPORT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "research/kda_system"))
from balanced_affinity import configure, verify
cpus = configure(64)
import torch
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
affinity = verify(64, cpus)

def load(name):
    receipt = json.loads((ROOT / ".cache/torch_extensions" / name / "receipt.json").read_text())
    assert receipt["complete"]
    for key, digest in (("source", "source_sha256"), ("binary", "binary_sha256")):
        assert hashlib.sha256((ROOT / receipt[key]).read_bytes()).hexdigest() == receipt[digest]
    torch.ops.load_library(str(ROOT / receipt["binary"]))
    return receipt

original = load("kda_short_conv_20261127")
candidate = load("kda_short_conv_interleaved_v5_20261127")
torch.manual_seed(20261127)
cases = []
for C in (1, 7, 15, 16, 17, 31, 32, 33, 64, 97, 12288):
    for B in (1, 4, 8):
        if C == 12288 and B == 8:
            variants = ((torch.bfloat16, 288, False), (torch.float32, 288, True))
        else:
            variants = tuple((dtype, pad, bias) for dtype in (torch.bfloat16, torch.float32)
                             for pad in (0, 7) for bias in (False, True))
        for state_dtype, pad, has_bias in variants:
            source = (torch.randn(B, C) * 0.2).to(torch.bfloat16)
            if pad:
                x = torch.empty_strided((B, C), (C + pad, 1), dtype=torch.bfloat16)
                x.copy_(source)
            else:
                x = source
            weight = (torch.randn(4, C) * 0.1).float().contiguous()
            bias = torch.randn(C).float() * 0.02 if has_bias else torch.empty(0, dtype=torch.float32)
            initial = (torch.randn(B + 3, C, 3) * 0.2).to(state_dtype).contiguous()
            slots = torch.tensor(random.Random(C * 100 + B).sample(range(B + 3), B),
                                 dtype=torch.int32)
            assert initial.stride(1) == 3 and initial.stride(2) == 1
            ref_state, scalar_state, vector_state = initial.clone(), initial.clone(), initial.clone()
            maximum = 0.0
            for step in range(4):
                if step:
                    new_source = (torch.randn(B, C) * 0.2).to(torch.bfloat16)
                    x.copy_(new_source)
                ref = torch.ops.kda_short_conv.decode(
                    x, weight, bias, ref_state, slots, B * C + 1)
                scalar = torch.ops.kda_short_conv_v5.decode(
                    x, weight, bias, scalar_state, slots, B * C + 1, 0)
                vector = torch.ops.kda_short_conv_v5.decode(
                    x, weight, bias, vector_state, slots, 64, 1)
                for got in (scalar, vector):
                    diff = float((ref.float() - got.float()).abs().max())
                    maximum = max(maximum, diff)
                    torch.testing.assert_close(got.float(), ref.float(), atol=0.03125, rtol=0.01)
                assert torch.equal(ref_state, scalar_state), ("scalar state", C, B, state_dtype, pad, has_bias, step)
                assert torch.equal(ref_state, vector_state), ("vector state", C, B, state_dtype, pad, has_bias, step)
            cases.append(dict(channels=C, batch=B, state_dtype=str(state_dtype),
                              pad=pad, bias=has_bias, max_output_abs=maximum,
                              state_exact=True))
            if C == 12288:
                print("VALIDATED", C, B, state_dtype, pad, has_bias, maximum, flush=True)
report = dict(complete=True, scope="Decode with production interleaved state layout; four continued steps per case",
              affinity=affinity, original_receipt=original, candidate_receipt=candidate,
              cases=len(cases), max_output_abs=max(x["max_output_abs"] for x in cases),
              states_exact=all(x["state_exact"] for x in cases),
              source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              rows=cases)
OUT.write_text(json.dumps(report, indent=2) + "\n")
print("INTERLEAVED VALIDATION PASSED", len(cases), "max_abs", report["max_output_abs"], flush=True)
