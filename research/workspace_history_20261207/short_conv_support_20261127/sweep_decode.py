"""Paired decode sweep of original and AVX-512 FP32-weight short conv; Docker only."""
from pathlib import Path
import hashlib
import json
import random
import statistics
import sys
import time

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
OUT = ROOT / "reports/kda_system/short_conv_support_20261127/sweep_decode_p0.json"
assert not OUT.exists()
OUT.parent.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "research/kda_system"))
from balanced_affinity import configure, verify
cpus = configure(64)
import torch
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
verify(64, cpus)

def load(name):
    r = json.loads((ROOT / ".cache/torch_extensions" / name / "receipt.json").read_text())
    assert r["complete"]
    assert hashlib.sha256((ROOT / r["source"]).read_bytes()).hexdigest() == r["source_sha256"]
    assert hashlib.sha256((ROOT / r["binary"]).read_bytes()).hexdigest() == r["binary_sha256"]
    torch.ops.load_library(str(ROOT / r["binary"]))
    return r
original = load("kda_short_conv_20261127")
candidate = load("kda_short_conv_avx512_20261127")
torch.manual_seed(20261127)
C, W = 12288, 4

def fixture(B, pad, dtype):
    src = (torch.randn(B, C) * 0.2).to(torch.bfloat16)
    x = src
    if pad:
        x = torch.empty_strided((B, C), (C + pad, 1), dtype=torch.bfloat16)
        x.copy_(src)
    weight = (torch.randn(C, W) * 0.1).T.contiguous()
    bias = torch.empty(0, dtype=torch.float32)
    state = (torch.randn(B + 1, W - 1, C) * 0.2).to(dtype).transpose(-1, -2)
    ids = torch.arange(B, dtype=torch.int32)
    return x, weight, bias, state, ids

def one_call(shape, state, arm):
    x, weight, bias, _, ids = shape
    if arm[0] == "original":
        return torch.ops.kda_short_conv.decode(x, weight, bias, state, ids, arm[1])
    return torch.ops.kda_short_conv_v3.decode(x, weight, bias, state, ids, arm[1])

cases = [
    ("A3B_B1_packed", 1, 0, torch.bfloat16, C + 1),
    ("A3B_B4_padded", 4, 288, torch.bfloat16, 64),
    ("A3B_B8_padded", 8, 288, torch.bfloat16, 256),
    ("K3_B4_packed_FP32_state", 4, 0, torch.float32, 64),
]
results = []
for name, B, pad, dtype, original_grain in cases:
    shape = fixture(B, pad, dtype)
    arms = [("original", original_grain)] + [("avx512", g) for g in [64, 128, 256, 512, 1024, 4096, B * C + 1]]
    for arm in arms:
        state = shape[3].clone()
        for _ in range(10):
            one_call(shape, state, arm)
    samples = {arm: [] for arm in arms}
    for trial in range(5):
        order = arms[:]
        random.Random(20261127 + trial * 113 + B).shuffle(order)
        for arm in order:
            state = shape[3].clone()
            start = time.perf_counter_ns()
            for _ in range(30):
                one_call(shape, state, arm)
            samples[arm].append((time.perf_counter_ns() - start) / 1e6 / 30)
    medians = {arm: statistics.median(v) for arm, v in samples.items()}
    reference = medians[("original", original_grain)]
    ranked = sorted(((arm, value) for arm, value in medians.items() if arm[0] == "avx512"), key=lambda x: x[1])
    best_arm, best_ms = ranked[0]
    old_state, new_state = shape[3].clone(), shape[3].clone()
    for _ in range(4):
        ref = one_call(shape, old_state, ("original", original_grain))
        got = one_call(shape, new_state, best_arm)
        torch.testing.assert_close(got.float(), ref.float(), atol=0.03125, rtol=0.01)
    assert torch.equal(old_state, new_state), (name, "state")
    record = {
        "case": name, "batch": B, "pad": pad, "state_dtype": str(dtype),
        "original_grain": original_grain, "original_ms_per_call": reference,
        "best_arm": best_arm, "best_ms_per_call": best_ms, "ratio": reference / best_ms,
        "all": [{"arm": arm, "samples_ms_per_call": samples[arm], "median_ms_per_call": medians[arm]} for arm in arms],
        "state_exact_after_four": True,
    }
    results.append(record)
    print(name, "original", round(reference, 4), "best", best_arm, round(best_ms, 4), "ratio", round(reference / best_ms, 3), flush=True)
OUT.write_text(json.dumps({
    "scope": "One-process paired decode operator sweep; not a serving result",
    "cpus": cpus, "original_receipt": original, "candidate_receipt": candidate,
    "cases": results,
}, indent=2) + "\n")
print("SAVED", OUT, flush=True)
