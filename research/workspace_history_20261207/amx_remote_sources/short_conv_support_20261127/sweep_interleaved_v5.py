"""Paired operator sweep for production [slots,C,3] convolution states."""
from pathlib import Path
import hashlib
import json
import random
import statistics
import sys
import time

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
OUT = ROOT / "reports/kda_system/short_conv_support_20261127/sweep_interleaved_v5.json"
assert not OUT.exists()
OUT.parent.mkdir(parents=True, exist_ok=True)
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
    assert hashlib.sha256((ROOT / receipt["source"]).read_bytes()).hexdigest() == receipt["source_sha256"]
    assert hashlib.sha256((ROOT / receipt["binary"]).read_bytes()).hexdigest() == receipt["binary_sha256"]
    torch.ops.load_library(str(ROOT / receipt["binary"]))
    return receipt

original = load("kda_short_conv_20261127")
candidate = load("kda_short_conv_interleaved_v5_20261127")
torch.manual_seed(20261127)
C, W = 12288, 4

def fixture(batch, pad, state_dtype):
    src = (torch.randn(batch, C) * 0.2).to(torch.bfloat16)
    x = src
    if pad:
        x = torch.empty_strided((batch, C), (C + pad, 1), dtype=torch.bfloat16)
        x.copy_(src)
    weight = (torch.randn(W, C) * 0.1).float().contiguous()
    bias = torch.empty(0, dtype=torch.float32)
    state = (torch.randn(batch + 1, C, W - 1) * 0.2).to(state_dtype).contiguous()
    ids = torch.arange(batch, dtype=torch.int32)
    assert state.stride(1) == 3
    return x, weight, bias, state, ids

def call(shape, state, arm):
    x, weight, bias, _, ids = shape
    if arm[0] == "old":
        return torch.ops.kda_short_conv.decode(x, weight, bias, state, ids, arm[1])
    return torch.ops.kda_short_conv_v5.decode(x, weight, bias, state, ids, arm[1], arm[2])

rows = []
cases = (
    ("A3B_B1_padded", 1, 288, torch.bfloat16, C + 1),
    ("A3B_B4_padded", 4, 288, torch.bfloat16, 64),
    ("A3B_B7_padded", 7, 288, torch.bfloat16, 256),
    ("A3B_B8_padded", 8, 288, torch.bfloat16, 256),
    ("K3_B4_FP32_state", 4, 0, torch.float32, 64),
)
for name, batch, pad, dtype, old_grain in cases:
    shape = fixture(batch, pad, dtype)
    arms = [("old", old_grain)] + [
        ("fused", grain, mode)
        for mode in (0, 1)
        for grain in (batch * C + 1, 64, 256, 1024)
    ]
    for arm in arms:
        state = shape[3].clone()
        for _ in range(8):
            call(shape, state, arm)
    samples = {arm: [] for arm in arms}
    for window in range(5):
        order = arms[:]
        random.Random(20261127 + batch * 103 + window * 113).shuffle(order)
        for arm in order:
            state = shape[3].clone()
            t0 = time.perf_counter_ns()
            for _ in range(30):
                call(shape, state, arm)
            samples[arm].append((time.perf_counter_ns() - t0) / 1e6 / 30)
    med = {arm: statistics.median(z) for arm, z in samples.items()}
    baseline = med[("old", old_grain)]
    ranked = sorted(((arm, z) for arm, z in med.items() if arm[0] == "fused"),
                    key=lambda t: t[1])
    for arm in (ranked[0][0],):
        ref_state, opt_state = shape[3].clone(), shape[3].clone()
        for _ in range(4):
            ref = call(shape, ref_state, ("old", old_grain))
            got = call(shape, opt_state, arm)
            torch.testing.assert_close(got.float(), ref.float(), atol=0.03125, rtol=0.01)
        assert torch.equal(ref_state, opt_state)
    row = dict(case=name, batch=batch, pad=pad, state_dtype=str(dtype),
               old_grain=old_grain, old_ms=baseline,
               best_arm=ranked[0][0], best_ms=ranked[0][1],
               best_ratio=baseline / ranked[0][1],
               top8=[dict(arm=a, ms=z, ratio=baseline/z) for a, z in ranked[:8]],
               arms=[dict(arm=a, samples=samples[a], median_ms=med[a]) for a in arms],
               state_exact=True)
    rows.append(row)
    print("SWEEP", name, "old", round(baseline, 4), "best", row["best_arm"],
          round(row["best_ms"], 4), "ratio", round(row["best_ratio"], 3), flush=True)
OUT.write_text(json.dumps(dict(complete=True, affinity=affinity,
                               original_receipt=original, candidate_receipt=candidate,
                               rows=rows), indent=2) + "\n")
print("SAVED", OUT, flush=True)
