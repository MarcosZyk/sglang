"""Independent FP64 recurrence and randomized team-synchronization checks."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import math
import sys

assert Path("/.dockerenv").exists()
parser = argparse.ArgumentParser()
parser.add_argument("--rep", type=int, required=True)
args = parser.parse_args()
ROOT = Path("/workspace")
HERE = Path(__file__).resolve().parent
OUT = ROOT / "reports/kda_system/cooperative_head_20261130"
OUT.mkdir(parents=True, exist_ok=True)
DEST = OUT / f"independent_rep{args.rep}.json"
assert not DEST.exists(), DEST
sys.path.insert(0, str(ROOT / "research/kda_system"))
from balanced_affinity import configure, verify
cpus = configure(64)
import torch
torch.set_grad_enabled(False)
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
binary = ROOT / ".cache/torch_extensions/kda_cache_team_20261130/kda_cache_team_experiment.so"
torch.ops.load_library(str(binary))
D = 128


def error(actual, expected):
    delta = actual.double() - expected.double()
    denom = expected.double().square().mean().sqrt().clamp_min(1e-12)
    return {
        "finite": bool(torch.isfinite(actual).all()),
        "max_abs": float(delta.abs().max()) if delta.numel() else 0.0,
        "normalized_rms": float(delta.square().mean().sqrt() / denom) if delta.numel() else 0.0,
    }


def oracle(q, k, v, g, beta, initial, indices, cu):
    """Token-by-token FP64 recurrence; no chunking, packing, AMX or shared C++ helpers."""
    q, k, v, g, beta = (x.double() for x in (q, k, v, g, beta))
    q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt() / math.sqrt(D)
    k = k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    state = initial.double().clone()
    output = torch.zeros_like(v)
    for n, slot in enumerate(indices.tolist()):
        if slot < 0:
            continue
        live = state[slot]
        for t in range(int(cu[n]), int(cu[n + 1])):
            live.mul_(g[t].exp()[:, None, :])
            prediction = torch.bmm(live, k[t].unsqueeze(-1)).squeeze(-1)
            delta = beta[t, :, None] * (v[t] - prediction)
            live.add_(delta[:, :, None] * k[t, :, None, :])
            output[t] = torch.bmm(live, q[t].unsqueeze(-1)).squeeze(-1)
    return output, state


def operands(lengths, heads, slots, seed, noncompact=False):
    torch.manual_seed(seed)
    total = sum(lengths)
    width = heads * (2 if noncompact else 1)
    def bf():
        x = torch.randn(total, width, D).bfloat16()
        return x[:, ::2] if noncompact else x
    q, k, v = bf(), bf(), bf()
    v = v * 0.1
    raw = torch.randn(total, heads, D)
    g = (-3.0 * torch.sigmoid(raw)).contiguous()
    beta = torch.sigmoid(torch.randn(total, heads)).contiguous()
    if total:
        q[0].zero_()
        k[0].zero_()
        g[::17, :, ::19] = -1e-5
        beta[::11] = 0.0
        beta[7::13] = 1.0
    cu = torch.tensor([0, *[sum(lengths[:n]) for n in range(1, len(lengths) + 1)]], dtype=torch.int32)
    idx = torch.tensor(slots, dtype=torch.int32)
    nslots = max(3, max(slots, default=-1) + 3)
    initial = torch.randn(nslots, heads, D, D).mul_(0.01)
    return q, k, v, g, beta, initial, idx, cu


def compare(name, params, variants, check_oracle=False):
    q, k, v, g, beta, initial, idx, cu = params
    state_ref = initial.clone()
    ref, returned = torch.ops.kda_cache_vecnorm.reference(
        q, k, v, g, beta, state_ref, idx, cu, 32, 8, 447)
    assert returned.data_ptr() == state_ref.data_ptr()
    row = {"case": name, "lengths": (cu[1:] - cu[:-1]).tolist(),
           "heads": q.size(1), "variants": []}
    if check_oracle:
        expect_out, expect_state = oracle(q, k, v, g, beta, initial, idx, cu)
        used = sorted(set(slot for slot in idx.tolist() if slot >= 0))
        out_error = error(ref, expect_out)
        state_error = error(state_ref[used], expect_state[used])
        assert out_error["finite"] and state_error["finite"]
        assert out_error["normalized_rms"] < 0.02, (name, "output", out_error)
        assert state_error["normalized_rms"] < 0.02, (name, "state", state_error)
        row["fp64_oracle"] = {"output": out_error, "active_state": state_error}
    for pv, window, output_mode in variants:
        state = initial.clone()
        result, returned = torch.ops.kda_cache_team.prefill(
            q, k, v, g, beta, state, idx, cu,
            32, pv, window, 0, 0, output_mode, True)
        assert returned.data_ptr() == state.data_ptr(), (name, "state alias")
        assert torch.equal(result, ref), (name, pv, window, output_mode, "output",
                                          error(result, ref))
        assert torch.equal(state, state_ref), (name, pv, window, output_mode, "state",
                                               error(state, state_ref))
        row["variants"].append({"pv": pv, "window": window, "output_mode": output_mode,
                                "output_and_state_bitwise": True})
    untouched = sorted(set(range(initial.size(0))) - set(slot for slot in idx.tolist() if slot >= 0))
    assert torch.equal(state_ref[untouched], initial[untouched]), (name, "unused state")
    for n, slot in enumerate(idx.tolist()):
        if slot < 0:
            assert torch.count_nonzero(ref[int(cu[n]):int(cu[n + 1])]) == 0
    return row


records = []
oracle_cases = [
    ("before_chunk", [31], 2, [0], False),
    ("after_chunk", [33], 2, [0], False),
    ("before_window", [255], 2, [0], False),
    ("after_window", [257], 2, [0], False),
    ("second_window", [513], 1, [0], False),
    ("ragged_invalid_reordered", [17, 257, 33], 2, [-1, 2, 0], True),
]
for n, (name, lengths, heads, slots, noncompact) in enumerate(oracle_cases):
    params = operands(lengths, heads, slots, 810000 + args.rep * 1000 + n, noncompact)
    records.append(compare(name, params, [(2, 1, 0), (2, 8, 0), (4, 8, 1)],
                           check_oracle=True))
    print("ORACLE_PASS", args.rep, name, flush=True)

# Full 64-worker occupancy, with changing inputs and window boundary lengths.
lengths = [1, 32, 33, 255, 256, 257, 511, 512, 513, 767, 768, 769,
           1023, 1024, 1025, 1537]
for n, length in enumerate(lengths):
    params = operands([length], 32, [0], 820000 + args.rep * 1000 + n)
    variants = [(2, 8, n % 3)]
    if n % 4 == 0:
        variants.append((2, 2, 0))
    records.append(compare(f"full_H32_L{length}", params, variants))
    print("RANDOM_PASS", args.rep, length, flush=True)

# Same state pool and reusable workspaces across uneven consecutive forwards.
params = operands([257], 32, [0], 830000 + args.rep)
q, k, v, g, beta, initial, idx, cu = params
state_ref, state_team = initial.clone(), initial.clone()
for step in range(4):
    ref, _ = torch.ops.kda_cache_vecnorm.reference(
        q, k, v, g, beta, state_ref, idx, cu, 32, 8, 447)
    got, _ = torch.ops.kda_cache_team.prefill(
        q, k, v, g, beta, state_team, idx, cu, 32, 2, 8, 0, 0, 0, True)
    assert torch.equal(got, ref) and torch.equal(state_team, state_ref), ("continuation", step)
records.append({"case": "continuation_4x257", "variants": 4,
                "output_and_state_bitwise": True})

# Profiled entrypoint must perform the same computation.
state = initial.clone()
profiled, returned, mapping = torch.ops.kda_cache_team.profile_prefill(
    q, k, v, g, beta, state, idx, cu, 32, 2, 8, 0, 0, 0, True)
state_ref = initial.clone()
plain, _ = torch.ops.kda_cache_team.prefill(
    q, k, v, g, beta, state_ref, idx, cu, 32, 2, 8, 0, 0, 0, True)
assert torch.equal(profiled, plain) and torch.equal(state, state_ref)
assert returned.data_ptr() == state.data_ptr() and mapping.shape == (64, 9)
records.append({"case": "profiled_vs_plain", "output_and_state_bitwise": True})

# Rejected metadata must leave caller-owned state intact.
for bad_idx, bad_cu in [
    (torch.tensor([3], dtype=torch.int32), cu),
    (idx, torch.tensor([1, 257], dtype=torch.int32)),
    (idx, torch.tensor([0, 256], dtype=torch.int32)),
]:
    state = initial.clone()
    try:
        torch.ops.kda_cache_team.prefill(
            q, k, v, g, beta, state, bad_idx, bad_cu, 32, 2, 8, 0, 0, 0, True)
    except RuntimeError:
        pass
    else:
        raise AssertionError("malformed metadata accepted")
    assert torch.equal(state, initial), "state changed before metadata rejection"
records.append({"case": "reject_malformed_metadata", "checks": 3})

result = {
    "complete": True,
    "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "rep": args.rep,
    "records": records,
    "oracle_cases": len(oracle_cases),
    "random_full_H32_cases": len(lengths),
    "bitwise_variant_checks": sum(len(x.get("variants", []))
                                  for x in records if isinstance(x.get("variants"), list)) + 4 + 1,
    "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
    "source_sha256": hashlib.sha256((HERE / "cooperative_head.inc").read_bytes()).hexdigest(),
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "affinity": verify(64, cpus),
}
DEST.write_text(json.dumps(result, indent=2) + "\n")
print("INDEPENDENT_COMPLETE", args.rep, result["oracle_cases"],
      result["random_full_H32_cases"], result["bitwise_variant_checks"], DEST, flush=True)
