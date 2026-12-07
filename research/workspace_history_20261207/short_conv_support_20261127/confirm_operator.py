"""Independent-process paired confirmation of the FP32 support kernel; Docker only."""
from pathlib import Path
import argparse
import hashlib
import json
import random
import statistics
import subprocess
import sys
import time

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
BASE = ROOT / "reports/kda_system/short_conv_support_20261127"
parser = argparse.ArgumentParser()
parser.add_argument("--rep", type=int)
parser.add_argument("--all", action="store_true")
args = parser.parse_args()
if args.all:
    for rep in range(3):
        subprocess.run([sys.executable, __file__, "--rep", str(rep)], check=True)
    raise SystemExit(0)
assert args.rep is not None
OUT = BASE / ("operator_confirm_r%d.json" % args.rep)
assert not OUT.exists()
BASE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "research/kda_system"))
from balanced_affinity import configure, verify
cpus = configure(64)
import torch
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
affinity = verify(64, cpus)

def load(name):
    r = json.loads((ROOT / ".cache/torch_extensions" / name / "receipt.json").read_text())
    assert r["complete"]
    assert hashlib.sha256((ROOT / r["source"]).read_bytes()).hexdigest() == r["source_sha256"]
    assert hashlib.sha256((ROOT / r["binary"]).read_bytes()).hexdigest() == r["binary_sha256"]
    torch.ops.load_library(str(ROOT / r["binary"]))
    return r
original = load("kda_short_conv_20261127")
candidate = load("kda_short_conv_support_v4_20261127")
torch.manual_seed(20261127 + args.rep)
C, W = 12288, 4

def prefill_fixture(lengths, pad, state_dtype, initial=False):
    T, B = sum(lengths), len(lengths)
    src = (torch.randn(T, C) * 0.2).to(torch.bfloat16).T
    x = src
    if pad:
        x = torch.empty_strided((C, T), (1, C + pad), dtype=torch.bfloat16)
        x.copy_(src)
    weight = (torch.randn(C, W) * 0.1).T.contiguous()
    bias = torch.empty(0, dtype=torch.float32)
    state = (torch.randn(B + 1, W - 1, C) * 0.2).to(state_dtype).transpose(-1, -2)
    flags = torch.full((B,), initial, dtype=torch.bool)
    ids = torch.arange(B, dtype=torch.int32)
    starts = torch.tensor([0] + [sum(lengths[:i]) for i in range(1, B + 1)], dtype=torch.int32)
    return x, weight, bias, state, flags, ids, starts

def prefill_call(shape, state, arm, old_grain, new_grain, tile):
    x, weight, bias, _, flags, ids, starts = shape
    if arm.startswith("reference"):
        return torch.ops.kda_short_conv.prefill(x, weight, bias, state, flags, ids, starts, old_grain)
    return torch.ops.kda_short_conv_v4.prefill(x, weight, bias, state, flags, ids, starts, new_grain, tile)

def decode_fixture(batch, pad, state_dtype):
    src = (torch.randn(batch, C) * 0.2).to(torch.bfloat16)
    x = src
    if pad:
        x = torch.empty_strided((batch, C), (C + pad, 1), dtype=torch.bfloat16)
        x.copy_(src)
    weight = (torch.randn(C, W) * 0.1).T.contiguous()
    bias = torch.empty(0, dtype=torch.float32)
    state = (torch.randn(batch + 1, W - 1, C) * 0.2).to(state_dtype).transpose(-1, -2)
    ids = torch.arange(batch, dtype=torch.int32)
    return x, weight, bias, state, ids

def decode_call(shape, state, arm, old_grain, new_grain):
    x, weight, bias, _, ids = shape
    if arm.startswith("reference"):
        return torch.ops.kda_short_conv.decode(x, weight, bias, state, ids, old_grain)
    return torch.ops.kda_short_conv_v4.decode(x, weight, bias, state, ids, new_grain)

cases = [
    ("S_B1_padded", "prefill", [326], 288, torch.bfloat16, False, 1, 1, 256),
    ("M_B1_padded", "prefill", [1286], 288, torch.bfloat16, False, 1, 32, 256),
    ("L_B1_padded", "prefill", [6843], 288, torch.bfloat16, False, 106, 128, 512),
    ("M_B4_padded", "prefill", [1286, 1286, 1286, 238], 288, torch.bfloat16, False, 64, 128, 512),
    ("M_B4_ragged", "prefill", [326, 624, 1286, 1860], 288, torch.bfloat16, True, 64, 128, 512),
    ("M_B8_padded", "prefill", [512] * 8, 288, torch.bfloat16, False, 64, 128, 512),
    ("K3_chat", "prefill", [256], 0, torch.float32, False, 4, 8, 512),
    ("K3_large", "prefill", [1024], 0, torch.float32, False, 16, 32, 512),
    ("K3_ragged", "prefill", [64, 384], 0, torch.float32, True, 7, 16, 512),
    ("D_B1_padded", "decode", 1, 288, torch.bfloat16, True, C + 1, C + 1, 0),
    ("D_B4_padded", "decode", 4, 288, torch.bfloat16, True, 64, 4 * C + 1, 0),
    ("D_B8_padded", "decode", 8, 288, torch.bfloat16, True, 256, 64, 0),
]
rows = []
for name, phase, shape_spec, pad, dtype, initial, old_grain, new_grain, tile in cases:
    shape = prefill_fixture(shape_spec, pad, dtype, initial) if phase == "prefill" else decode_fixture(shape_spec, pad, dtype)
    ref_state, opt_state = shape[3].clone(), shape[3].clone()
    if phase == "prefill":
        ref = prefill_call(shape, ref_state, "reference_A", old_grain, new_grain, tile)
        got = prefill_call(shape, opt_state, "candidate", old_grain, new_grain, tile)
    else:
        for _ in range(4):
            ref = decode_call(shape, ref_state, "reference_A", old_grain, new_grain)
            got = decode_call(shape, opt_state, "candidate", old_grain, new_grain)
    diff = (ref.float() - got.float()).abs()
    torch.testing.assert_close(got.float(), ref.float(), atol=0.03125, rtol=0.01)
    assert torch.equal(ref_state, opt_state), (name, "state")
    arms = ("reference_A", "candidate", "reference_B")
    for arm in arms:
        state = shape[3].clone()
        if phase == "prefill":
            prefill_call(shape, state, arm, old_grain, new_grain, tile)
        else:
            for _ in range(12):
                decode_call(shape, state, arm, old_grain, new_grain)
    samples = {arm: [] for arm in arms}
    for window in range(7):
        order = list(arms)
        random.Random(20261127 + args.rep * 1009 + window * 113 + len(name)).shuffle(order)
        for arm in order:
            state = shape[3].clone()
            start = time.perf_counter_ns()
            if phase == "prefill":
                prefill_call(shape, state, arm, old_grain, new_grain, tile)
                denominator = 1
            else:
                for _ in range(30):
                    decode_call(shape, state, arm, old_grain, new_grain)
                denominator = 30
            samples[arm].append((time.perf_counter_ns() - start) / 1e6 / denominator)
    med = {arm: statistics.median(values) for arm, values in samples.items()}
    base = (med["reference_A"] + med["reference_B"]) / 2
    ratio = base / med["candidate"]
    aa = abs(med["reference_A"] - med["reference_B"]) / base
    row = {
        "case": name, "phase": phase, "shape": shape_spec, "pad": pad, "state_dtype": str(dtype),
        "reference_grain": old_grain, "candidate_grain": new_grain, "candidate_tile": tile,
        "reference_ms": base, "candidate_ms": med["candidate"], "paired_ratio": ratio,
        "AA_fraction": aa, "max_output_abs": float(diff.max()), "state_exact": True,
        "samples_ms": samples,
    }
    rows.append(row)
    print("CONFIRM", args.rep, name, round(base, 4), round(med["candidate"], 4), round(ratio, 3), "AA", round(aa, 4), flush=True)
OUT.write_text(json.dumps({
    "complete": True, "scope": "Synthetic paired operator confirmation, three fresh Docker processes; no serving inference",
    "rep": args.rep, "affinity": affinity,
    "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "original_receipt": original, "candidate_receipt": candidate,
    "rows": rows,
}, indent=2) + "\n")
print("SAVED", OUT, flush=True)
