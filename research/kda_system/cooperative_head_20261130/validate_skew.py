"""Deliberately stagger team workers and compare every output/state bit."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import sys

assert Path("/.dockerenv").exists()
parser = argparse.ArgumentParser()
parser.add_argument("--rep", type=int, required=True)
args = parser.parse_args()
ROOT = Path("/workspace")
OUT = ROOT / "reports/kda_system/cooperative_head_20261130"
DEST = OUT / f"skew_rep{args.rep}.json"
assert not DEST.exists(), DEST
sys.path.insert(0, str(ROOT / "research/kda_system"))
from balanced_affinity import configure, verify
cpus = configure(64)
import torch
torch.set_grad_enabled(False)
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
binary = ROOT / ".cache/torch_extensions/kda_cache_team_skew_20261201/kda_cache_team_skew_20261201.so"
torch.ops.load_library(str(binary))

cases = [
    ("W1_one_slot_reuse", 65, 2, 1),
    ("W8_first_handoff", 257, 2, 8),
    ("W8_two_handoffs", 513, 2, 8),
    ("W8_full_workers", 1025, 32, 8),
    ("W1_full_workers", 257, 32, 1),
]
records = []
for n, (name, length, heads, window) in enumerate(cases):
    torch.manual_seed(950000 + args.rep * 1000 + n)
    q = torch.randn(length, heads, 128).bfloat16()
    k = torch.randn(length, heads, 128).bfloat16()
    v = (torch.randn(length, heads, 128) * 0.1).bfloat16()
    g = (-3 * torch.sigmoid(torch.randn(length, heads, 128))).contiguous()
    beta = torch.sigmoid(torch.randn(length, heads)).contiguous()
    idx = torch.tensor([0], dtype=torch.int32)
    cu = torch.tensor([0, length], dtype=torch.int32)
    initial = torch.randn(2, heads, 128, 128).mul_(0.01)
    reference_state = initial.clone()
    expect, _ = torch.ops.kda_cache_vecnorm.reference(
        q, k, v, g, beta, reference_state, idx, cu, 32, 8, 447)
    state = initial.clone()
    got, returned = torch.ops.kda_cache_team.prefill(
        q, k, v, g, beta, state, idx, cu, 32, 2, window, 0, 0, 0, True)
    assert returned.data_ptr() == state.data_ptr()
    assert torch.equal(expect, got) and torch.equal(reference_state, state), name
    assert torch.equal(state[1], initial[1])
    records.append({"case": name, "length": length, "heads": heads, "window": window,
                    "output_and_state_bitwise": True})
    print("SKEW_PASS", args.rep, name, flush=True)

result = {
    "complete": True,
    "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "rep": args.rep,
    "records": records,
    "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
    "source_sha256": hashlib.sha256(
        (ROOT / "research/kda_system/cooperative_head_20261130/cooperative_head.inc").read_bytes()
    ).hexdigest(),
    "affinity": verify(64, cpus),
}
DEST.write_text(json.dumps(result, indent=2) + "\n")
print("SKEW_COMPLETE", args.rep, len(records), DEST, flush=True)
