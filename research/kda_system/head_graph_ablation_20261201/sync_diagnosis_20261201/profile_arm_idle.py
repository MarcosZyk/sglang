"""Profile fixed value-only or team core after idle and immediate repeat."""
from pathlib import Path
import argparse
import ctypes
import datetime
import hashlib
import importlib.util
import json
import os
import statistics
import sys
import time

assert Path("/.dockerenv").exists()
parser = argparse.ArgumentParser()
parser.add_argument("--rep", type=int, required=True)
parser.add_argument("--arm", choices=("value", "team"), required=True)
args = parser.parse_args()
assert args.rep in (0, 1, 2)
ROOT = Path("/workspace")
OUT = ROOT / "reports/kda_system/head_graph_ablation_20261201/sync_diagnosis_20261201"
OUT.mkdir(parents=True, exist_ok=True)
DEST = OUT / f"{args.arm}_rep{args.rep}.json"
assert not DEST.exists(), DEST
TRACE = (ROOT / "reports/kda_system/cooperative_head_20261130/fused_gate_20261201"
         / "capture_20261201T021443Z/raw_a3b_layer1_4096.pt")
sys.path.insert(0, str(ROOT / "research/kda_system"))
from balanced_affinity import cpus_for
cpus = cpus_for(64)
assert set(cpus) <= os.sched_getaffinity(0)
os.sched_setaffinity(0, cpus)
os.environ["OMP_NUM_THREADS"] = "64"
os.environ["MKL_NUM_THREADS"] = "64"
for key in ("OMP_PLACES", "OMP_PROC_BIND", "OMP_WAIT_POLICY"):
    os.environ.pop(key, None)
import torch
import sgl_kernel
torch.set_grad_enabled(False)
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
binding_map = torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str, cpus)))
binary = ROOT / ".cache/torch_extensions/kda_cache_team_only_e2e_20261201/kda_cache_team_only_e2e_20261201.so"
torch.ops.load_library(str(binary))
pool_so = ROOT / ".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so"
spec = importlib.util.spec_from_file_location("cpu_activation_pool_20261129", pool_so)
pool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pool)
assert pool.install(1 << 20, 512 << 20)
assert pool.reserve(4096 * 32 * 128 * 2, 6)
pool.activate()
data = torch.load(TRACE, map_location="cpu", weights_only=False)
T, H, D = data["q"].shape
assert (T, H, D) == (4096, 32, 128)
joined = torch.cat([data[name].reshape(T, H * D) for name in ("q", "k", "v")], dim=1)
q, k, v = (joined.narrow(1, part * H * D, H * D).view(T, H, D) for part in range(3))
raw = data["raw_gate"].reshape(T, H, D).float()
bias = data["dt_bias"].reshape(1, H, D).float()
factor = data["A_log"].reshape(1, H, 1).float().exp()
gate = (-torch.nn.functional.softplus(raw + bias) * factor).contiguous()
beta = data["raw_beta"].float().sigmoid().contiguous()
initial = data["initial_state"].clone()
state = initial.clone()
indices = data["idx"].to(torch.int32).contiguous()
boundaries = data["cu"].to(torch.int32).contiguous()


def measure(reset=True):
    if reset:
        state.copy_(initial)
    started = time.perf_counter_ns()
    window, prep_mode = (8, 0) if args.arm == "team" else (1, 1)
    output, returned, workers = torch.ops.kda_cache_team.profile_prefill(
        q, k, v, gate, beta, state, indices, boundaries,
        32, 2, window, 0, prep_mode, 0, True)
    envelope = (time.perf_counter_ns() - started) / 1e6
    assert returned.data_ptr() == state.data_ptr()
    rows = workers.tolist()
    active = [row for row in rows if row[2] >= 0]
    assert len(active) == 64
    critical = max(active, key=lambda row: row[7])
    return {
        "envelope_ms": envelope,
        "loop_max_ms": max(row[7] for row in active),
        "launch_and_tail_ms": envelope - max(row[7] for row in active),
        "prep_sum_ms": sum(row[4] for row in active),
        "consume_sum_ms": sum(row[5] for row in active),
        "wait_sum_ms": sum(row[6] for row in active),
        "wait_max_ms": max(row[6] for row in active),
        "critical_prep_ms": critical[4],
        "critical_consume_ms": critical[5],
        "critical_wait_ms": critical[6],
        "critical_tid": rows.index(critical),
        "worker_cpus": [int(row[0]) for row in rows],
        "worker_affinity_counts": [int(row[8]) for row in rows],
    }


for _ in range(4):
    measure()
rounds = []
for step in range(30):
    state.copy_(initial)
    time.sleep(0.02)
    cold = measure(False)
    warm = measure()
    rounds.append({"cold": cold, "warm": warm})
keys = ("envelope_ms", "loop_max_ms", "launch_and_tail_ms",
        "prep_sum_ms", "consume_sum_ms", "wait_sum_ms", "wait_max_ms",
        "critical_prep_ms", "critical_consume_ms", "critical_wait_ms")
medians = {phase: {key: statistics.median(row[phase][key] for row in rounds)
                   for key in keys} for phase in ("cold", "warm")}
result = {
    "complete": True,
    "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "rep": args.rep,
    "arm": args.arm,
    "configuration": {"pv": 2, "window": 8 if args.arm == "team" else 1,
                      "scope": "team", "prep_mode": "shared" if args.arm == "team" else "replicated"},
    "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
    "trace_sha256": hashlib.sha256(TRACE.read_bytes()).hexdigest(),
    "binding_map": binding_map,
    "parity_affinity": all(sorted(row[phase]["worker_cpus"]) == sorted(cpus)
                           and all(x == 1 for x in row[phase]["worker_affinity_counts"])
                           for row in rounds for phase in ("cold", "warm")),
    "idle_ms": 20,
    "medians": medians,
    "rounds": rounds,
}
assert result["parity_affinity"]
pool.deactivate()
DEST.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print("ARM_IDLE_PROFILE", args.arm, args.rep, medians, flush=True)
