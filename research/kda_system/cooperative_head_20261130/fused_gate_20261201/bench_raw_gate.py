"""Paired one-call raw gate -> recurrent core benchmark on a captured A3B trace."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import math
import random
import statistics
import sys
import time

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
parser = argparse.ArgumentParser()
parser.add_argument("--trace", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--rounds", type=int, default=20)
args = parser.parse_args()
assert args.rounds >= 5
sys.path.insert(0, str(ROOT / "research/kda_system"))
from balanced_affinity import configure, verify
cpus = configure(64)
import torch
torch.set_grad_enabled(False)
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
for rel in (
    ".cache/torch_extensions/kda_cache_vecnorm_20261201/kda_cache_vecnorm.so",
    ".cache/torch_extensions/kda_cache_team_only_e2e_20261201/kda_cache_team_only_e2e_20261201.so",
    ".cache/torch_extensions/kda_cache_fused_gate_20261201/kda_cache_fused_gate_20261201.so",
    ".cache/torch_extensions/kda_gate_core_ab_20261201/kda_gate_core_ab_20261201.so",
):
    torch.ops.load_library(str(ROOT / rel))
data = torch.load(args.trace, map_location="cpu", weights_only=False)
q,k,v = (data[x] for x in ("q","k","v"))
raw_gate,raw_beta,A_log,dt_bias = (
    data[x] for x in ("raw_gate","raw_beta","A_log","dt_bias"))
A_log = A_log.reshape(-1).contiguous()
initial = data["initial_state"]
idx,cu = data["idx"],data["cu"]
bound = data["lower_bound"]
T,H = q.shape[:2]
assert T == 4096 and H == 32 and int(cu[-1]) == T
assert all(t.device.type == "cpu" for t in (q,k,v,raw_gate,raw_beta,A_log,dt_bias,initial,idx,cu))
torch.ops.kda_gate_core_ab.reserve(q,T,H)
arms = {"F0":0,"F1a":1,"F1b":1,"F2":2,"F3":3,"F4":4}
states = {name:initial.clone() for name in arms}
def forward(name):
    state = states[name]
    state.copy_(initial)
    output, returned = torch.ops.kda_gate_core_ab.forward(
        q,k,v,raw_gate,raw_beta,A_log,dt_bias,state,idx,cu,bound,arms[name],0)
    assert returned.data_ptr() == state.data_ptr()
    return output,state

# Complete raw-gate -> output/state numerical parity on the actual A3B tensors.
correctness = {}
ref_output,ref_state = forward("F0")
for name in arms:
    out, state = forward(name)
    delta = out.float() - ref_output.float()
    sdelta = state.float() - ref_state.float()
    rms = ref_output.float().square().mean().sqrt().clamp_min(1e-12)
    srms = ref_state.float().square().mean().sqrt().clamp_min(1e-12)
    row = {
        "output_bitwise":bool(torch.equal(out,ref_output)),
        "state_bitwise":bool(torch.equal(state,ref_state)),
        "output_max_abs":float(delta.abs().max()),
        "state_max_abs":float(sdelta.abs().max()),
        "output_normalized_rms":float(delta.square().mean().sqrt()/rms),
        "state_normalized_rms":float(sdelta.square().mean().sqrt()/srms),
        "output_finite":bool(torch.isfinite(out).all()),
        "state_finite":bool(torch.isfinite(state).all()),
    }
    assert row["output_finite"] and row["state_finite"], (name,row)
    # Real 4K recurrence amplifies sub-ULP FP32 alpha differences at BF16 rounding points.
    assert row["output_normalized_rms"] < 2e-4 and row["state_normalized_rms"] < 5e-5, (name,row)
    assert row["output_max_abs"] <= 3e-4 and row["state_max_abs"] <= 3e-4, (name,row)
    correctness[name] = row
print("FUSED_GATE_REAL_TRACE_PARITY_COMPLETE",json.dumps(correctness),flush=True)
for _ in range(3):
    for name in arms:
        forward(name)
rng = random.Random(args.seed)
rounds = []
for round_idx in range(args.rounds):
    order = list(arms)
    rng.shuffle(order)
    row = {"round":round_idx,"order":order,"ms":{}}
    for name in order:
        state = states[name]
        state.copy_(initial)
        started = time.perf_counter_ns()
        output, returned = torch.ops.kda_gate_core_ab.forward(
            q,k,v,raw_gate,raw_beta,A_log,dt_bias,state,idx,cu,bound,arms[name],0)
        elapsed = (time.perf_counter_ns()-started)/1e6
        assert returned.data_ptr() == state.data_ptr()
        row["ms"][name] = elapsed
    rounds.append(row)
    if round_idx % 5 == 0:
        print("FUSED_GATE_ROUND",round_idx,json.dumps(row["ms"]),flush=True)
def median(vals):
    return statistics.median(vals)
result = {
    "complete":True,
    "utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "seed":args.seed,
    "trace":str(args.trace),
    "trace_sha256":hashlib.sha256(args.trace.read_bytes()).hexdigest(),
    "length":T,"heads":H,"dtype":str(raw_gate.dtype),
    "lower_bound":bound if not math.isnan(bound) else "nan",
    "rounds":rounds,"correctness":correctness,
    "medians_ms":{name:median([r["ms"][name] for r in rounds]) for name in arms},
    "paired_speedups":{
        "F0_over_F2":median([r["ms"]["F0"]/r["ms"]["F2"] for r in rounds]),
        "F1_over_F3":median([r["ms"]["F1a"]/r["ms"]["F3"] for r in rounds]),
        "F1_over_F4":median([r["ms"]["F1a"]/r["ms"]["F4"] for r in rounds]),
        "F1_AA":median([r["ms"]["F1a"]/r["ms"]["F1b"] for r in rounds]),
    },
    "affinity":verify(64,cpus),
}
args.out.parent.mkdir(parents=True,exist_ok=True)
args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
print("FUSED_GATE_BENCH_COMPLETE",args.out,json.dumps(result["medians_ms"]),
      json.dumps(result["paired_speedups"]),flush=True)
