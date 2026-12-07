"""Paired sweep of original direct and token/channel-blocked FP32 short conv; Docker only."""
from pathlib import Path
import hashlib
import json
import random
import statistics
import sys
import time

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
OUT = ROOT / "reports/kda_system/short_conv_support_20261127/sweep_avx512_p0.json"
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
    p = ROOT / ".cache/torch_extensions" / name / "receipt.json"
    receipt = json.loads(p.read_text())
    source = ROOT / receipt["source"]
    binary = ROOT / receipt["binary"]
    assert receipt["complete"]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == receipt["source_sha256"]
    assert hashlib.sha256(binary.read_bytes()).hexdigest() == receipt["binary_sha256"]
    torch.ops.load_library(str(binary))
    return receipt
original = load("kda_short_conv_20261127")
candidate = load("kda_short_conv_avx512_20261127")
torch.manual_seed(20261127)
C, W = 12288, 4

def fixture(lengths, pad, state_dtype):
    T = sum(lengths)
    B = len(lengths)
    src = (torch.randn(T, C) * 0.2).to(torch.bfloat16).T
    x = src
    if pad:
        x = torch.empty_strided((C, T), (1, C + pad), dtype=torch.bfloat16)
        x.copy_(src)
    weight = (torch.randn(C, W) * 0.1).T.contiguous()
    bias = torch.empty(0, dtype=torch.float32)
    states = torch.zeros((B, W - 1, C), dtype=state_dtype).transpose(-1, -2)
    flags = torch.zeros(B, dtype=torch.bool)
    ids = torch.arange(B, dtype=torch.int32)
    starts = torch.tensor([0] + [sum(lengths[:i]) for i in range(1, B + 1)], dtype=torch.int32)
    return x, weight, bias, states, flags, ids, starts

def run(shape, arm):
    x, weight, bias, state, flags, ids, starts = shape
    if arm[0] == "original":
        return torch.ops.kda_short_conv.prefill(x, weight, bias, state, flags, ids, starts, arm[1])
    return torch.ops.kda_short_conv_v3.prefill(x, weight, bias, state, flags, ids, starts, arm[1], arm[2])

cases = [
    ("A3B_B1_padded", [1286], 288, torch.bfloat16, 1, [1, 4, 8, 16, 32]),
    ("A3B_B4_padded", [1024] * 4, 288, torch.bfloat16, 64, [16, 32, 64, 128]),
    ("A3B_B4_packed", [1024] * 4, 0, torch.bfloat16, 64, [16, 32, 64, 128]),
    ("K3_B1_packed", [1024], 0, torch.float32, 16, [4, 8, 16, 32]),
]
tiles = [128, 256, 512, 1024, 2048]
results = []
for case_name, lengths, pad, dtype, original_grain, grains in cases:
    shape = fixture(lengths, pad, dtype)
    arms = [("original", original_grain)] + [("blocked", g, tile) for g in grains for tile in tiles]
    for arm in arms:
        run(shape, arm)
    samples = {arm: [] for arm in arms}
    for trial in range(4):
        order = arms[:]
        random.Random(20261127 + trial * 117 + len(lengths) * 13).shuffle(order)
        for arm in order:
            start = time.perf_counter_ns()
            run(shape, arm)
            samples[arm].append((time.perf_counter_ns() - start) / 1e6)
    medians = {arm: statistics.median(v) for arm, v in samples.items()}
    reference = medians[("original", original_grain)]
    ranked = sorted(((arm, value) for arm, value in medians.items() if arm[0] == "blocked"), key=lambda x: x[1])
    best_arm, best_ms = ranked[0]
    baseline_state = shape[3].clone()
    candidate_state = shape[3].clone()
    x, weight, bias, _, flags, ids, starts = shape
    ref = torch.ops.kda_short_conv.prefill(x, weight, bias, baseline_state, flags, ids, starts, original_grain)
    got = torch.ops.kda_short_conv_v3.prefill(x, weight, bias, candidate_state, flags, ids, starts, best_arm[1], best_arm[2])
    diff = (ref.float() - got.float()).abs()
    torch.testing.assert_close(got.float(), ref.float(), atol=0.03125, rtol=0.01)
    assert torch.equal(baseline_state, candidate_state), (case_name, "state")
    record = {
        "case": case_name, "lengths": lengths, "pad": pad, "state_dtype": str(dtype),
        "original_grain": original_grain, "original_ms": reference,
        "best_arm": best_arm, "best_ms": best_ms, "ratio": reference / best_ms,
        "top10": [{"arm": arm, "median_ms": ms, "ratio": reference / ms} for arm, ms in ranked[:10]],
        "all": [{"arm": arm, "samples_ms": samples[arm], "median_ms": medians[arm]} for arm in arms],
        "output_max_abs": float(diff.max()), "state_exact": True,
    }
    results.append(record)
    print(case_name, "original", round(reference, 3), "best", best_arm, round(best_ms, 3), "ratio", round(reference / best_ms, 3), flush=True)
report = {
    "scope": "One-process paired operator geometry sweep; not a serving result",
    "cpus": cpus, "original_receipt": original, "candidate_receipt": candidate,
    "cases": results,
}
OUT.write_text(json.dumps(report, indent=2) + "\n")
print("SAVED", OUT, flush=True)
