"""Three fresh-process paired confirmations for the real SGLang conv-state layout."""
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
OUT = BASE / f"confirm_interleaved_v5_r{args.rep}.json"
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
    receipt = json.loads((ROOT / ".cache/torch_extensions" / name / "receipt.json").read_text())
    assert receipt["complete"]
    assert hashlib.sha256((ROOT / receipt["source"]).read_bytes()).hexdigest() == receipt["source_sha256"]
    assert hashlib.sha256((ROOT / receipt["binary"]).read_bytes()).hexdigest() == receipt["binary_sha256"]
    torch.ops.load_library(str(ROOT / receipt["binary"]))
    return receipt

original = load("kda_short_conv_20261127")
candidate = load("kda_short_conv_interleaved_v5_20261127")
torch.manual_seed(20261127 + args.rep)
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
    if arm == "reference_A" or arm == "reference_B":
        return torch.ops.kda_short_conv.decode(x, weight, bias, state, ids, old_grain)
    return torch.ops.kda_short_conv_v5.decode(x, weight, bias, state, ids, new_grain, mode)

cases = (
    ("A3B_B1_padded", 1, 288, torch.bfloat16, C + 1, C + 1, 1),
    ("A3B_B4_padded", 4, 288, torch.bfloat16, 64, 4 * C + 1, 1),
    ("A3B_B7_padded", 7, 288, torch.bfloat16, 256, 7 * C + 1, 1),
    ("A3B_B8_padded", 8, 288, torch.bfloat16, 256, 256, 1),
    ("K3_B4_FP32_state", 4, 0, torch.float32, 64, 4 * C + 1, 0),
)
rows = []
for name, B, pad, dtype, old_grain, new_grain, mode in cases:
    shape = fixture(B, pad, dtype)
    reference_state, candidate_state = shape[3].clone(), shape[3].clone()
    for _ in range(4):
        ref = call(shape, reference_state, "reference_A")
        got = call(shape, candidate_state, "candidate")
    diff = float((ref.float() - got.float()).abs().max())
    torch.testing.assert_close(got.float(), ref.float(), atol=0.03125, rtol=0.01)
    assert torch.equal(reference_state, candidate_state), (name, "state")
    arms = ("reference_A", "candidate", "reference_B")
    for arm in arms:
        state = shape[3].clone()
        for _ in range(12):
            call(shape, state, arm)
    samples = {arm: [] for arm in arms}
    for window in range(7):
        order = list(arms)
        random.Random(20261127 + args.rep * 1009 + window * 113 + B).shuffle(order)
        for arm in order:
            state = shape[3].clone()
            t0 = time.perf_counter_ns()
            for _ in range(30):
                call(shape, state, arm)
            samples[arm].append((time.perf_counter_ns() - t0) / 1e6 / 30)
    med = {arm: statistics.median(values) for arm, values in samples.items()}
    base = statistics.mean((med["reference_A"], med["reference_B"]))
    row = dict(case=name, batch=B, pad=pad, state_dtype=str(dtype),
               reference_grain=old_grain, candidate_grain=new_grain,
               vector_mode=mode, reference_ms=base, candidate_ms=med["candidate"],
               paired_ratio=base/med["candidate"],
               AA_fraction=abs(med["reference_A"]-med["reference_B"])/base,
               max_output_abs=diff, state_exact=True, samples_ms=samples)
    rows.append(row)
    print("CONFIRM", args.rep, name, "old", round(base, 4), "new",
          round(med["candidate"], 4), "ratio", round(row["paired_ratio"], 3),
          "AA", round(row["AA_fraction"], 3), flush=True)
OUT.write_text(json.dumps(dict(complete=True, rep=args.rep,
                               scope="Production interleaved state layout, synthetic operator",
                               affinity=affinity, original_receipt=original,
                               candidate_receipt=candidate, rows=rows,
                               source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
                          indent=2) + "\n")
print("SAVED", OUT, flush=True)
