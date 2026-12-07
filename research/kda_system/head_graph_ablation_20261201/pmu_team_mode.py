"""Measure team core frequency proxies with perf stat in warm vs 20ms-idle loops."""
from pathlib import Path
import argparse
import importlib.util
import json
import os
import statistics
import sys
import time

assert Path("/.dockerenv").exists()
parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=("warm", "idle"), required=True)
args = parser.parse_args()
ROOT = Path("/workspace")
TRACE = (ROOT / "reports/kda_system/cooperative_head_20261130/fused_gate_20261201"
         / "capture_20261201T021443Z/raw_a3b_layer1_4096.pt")
sys.path.insert(0, str(ROOT / "research/kda_system"))
from balanced_affinity import cpus_for
cpus = cpus_for(64)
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
torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str, cpus)))
torch.ops.load_library(str(ROOT / ".cache/torch_extensions/kda_cache_team_only_e2e_20261201/kda_cache_team_only_e2e_20261201.so"))
pool_so = ROOT / ".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so"
spec = importlib.util.spec_from_file_location("cpu_activation_pool_20261129", pool_so)
pool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pool)
assert pool.install(1 << 20, 512 << 20)
assert pool.reserve(4096 * 32 * 128 * 2, 6)
pool.activate()
data = torch.load(TRACE, map_location="cpu", weights_only=False)
T, H, D = data["q"].shape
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


def call():
    output, returned = torch.ops.kda_cache_team.prefill(
        q, k, v, gate, beta, state, indices, boundaries,
        32, 2, 8, 0, 0, 0, True)
    assert returned.data_ptr() == state.data_ptr()
    del output


for _ in range(8):
    state.copy_(initial)
    call()
print("PMU_READY", args.mode, flush=True)
time.sleep(5)
walls = []
cpus_ms = []
for _ in range(300):
    state.copy_(initial)
    if args.mode == "idle":
        time.sleep(0.02)
    c0 = time.process_time_ns()
    t0 = time.perf_counter_ns()
    call()
    walls.append((time.perf_counter_ns() - t0) / 1e6)
    cpus_ms.append((time.process_time_ns() - c0) / 1e6)
pool.deactivate()
result = {
    "mode": args.mode,
    "complete": True,
    "median_wall_ms": statistics.median(walls),
    "median_process_cpu_ms": statistics.median(cpus_ms),
    "mean_wall_ms": statistics.mean(walls),
    "mean_process_cpu_ms": statistics.mean(cpus_ms),
}
print("PMU_TEAM_MODE", json.dumps(result), flush=True)
