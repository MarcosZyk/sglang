"""Reconcile the historical 1.45x isolated core result with real A3B layer1."""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import math
import os
import ctypes
import random
import statistics
import sys
import time

assert Path("/.dockerenv").exists()
parser = argparse.ArgumentParser()
parser.add_argument("--rep", type=int, required=True)
args = parser.parse_args()
assert args.rep in (0, 1, 2)
ROOT = Path("/workspace")
OUT = ROOT / "reports/kda_system/head_graph_ablation_20261201/reconcile_ratio"
OUT.mkdir(parents=True, exist_ok=True)
DEST = OUT / f"rep{args.rep}_sgl_cold1g.json"
assert not DEST.exists(), DEST
OLD = ROOT / "reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
REAL = (ROOT / "reports/kda_system/cooperative_head_20261130/fused_gate_20261201" /
        "capture_20261201T021443Z/raw_a3b_layer1_4096.pt")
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
lib = ctypes.CDLL(str(ROOT / ".cache/affinity_probe/probe.so"))
worker_cpus = (ctypes.c_int * 64)()
worker_counts = (ctypes.c_int * 64)()
lib.probe(worker_cpus, worker_counts, ctypes.c_int(64))
assert sorted(worker_cpus) == sorted(cpus) and all(x == 1 for x in worker_counts)

for rel in (
    ".cache/torch_extensions/kda_cache_vecnorm_20261201/kda_cache_vecnorm.so",
    ".cache/torch_extensions/kda_cache_team_only_e2e_20261201/kda_cache_team_only_e2e_20261201.so",
):
    torch.ops.load_library(str(ROOT / rel))
pool_so = ROOT / ".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so"
spec = importlib.util.spec_from_file_location("cpu_activation_pool_20261129", pool_so)
pool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pool)
assert pool.install(1 << 20, 512 << 20)
assert pool.reserve(4096 * 32 * 128 * 2, 6)
pool.activate()
evict = torch.empty((1 << 30,), dtype=torch.uint8)
evict.fill_(0)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_old():
    data = torch.load(OLD, map_location="cpu", weights_only=True)
    q, k, v = (data[name].contiguous() for name in ("q", "k", "v"))
    g = data["g"].float().contiguous()
    beta = data["beta"].float().contiguous()
    state = torch.empty((1, 32, 128, 128), dtype=torch.float32)
    initial = torch.zeros_like(state)
    idx = torch.tensor([0], dtype=torch.int32)
    cu = torch.tensor([0, 4096], dtype=torch.int32)
    return q, k, v, g, beta, state, initial, idx, cu


def make_real():
    data = torch.load(REAL, map_location="cpu", weights_only=False)
    H, D = 32, 128
    joined = torch.cat([data[name].reshape(4096, H * D) for name in ("q", "k", "v")], dim=1)
    q, k, v = (joined.narrow(1, part * H * D, H * D).view(4096, H, D) for part in range(3))
    raw = data["raw_gate"].reshape(4096, H, D).float()
    bias = data["dt_bias"].reshape(1, H, D).float()
    factor = data["A_log"].reshape(1, H, 1).float().exp()
    g = (-torch.nn.functional.softplus(raw + bias) * factor).contiguous()
    beta = data["raw_beta"].float().sigmoid().contiguous()
    state = data["initial_state"].clone()
    initial = state.clone()
    idx = data["idx"].to(torch.int32).contiguous()
    cu = data["cu"].to(torch.int32).contiguous()
    return q, k, v, g, beta, state, initial, idx, cu


def run_case(name, values):
    q, k, v, g, beta, state, initial, idx, cu = values
    assert q.shape == (4096, 32, 128) and q.stride() == (12288, 128, 1)
    assert g.shape == q.shape and beta.shape == (4096, 32)
    arms = ("owner_mode8", "owner_mode7", "team_w8")
    def call(arm):
        state.copy_(initial)
        if arm == "owner_mode8":
            return torch.ops.kda_cache_vecnorm.reference_output(
                q, k, v, g, beta, state, idx, cu, 32, 8, 447, 0)
        if arm == "owner_mode7":
            return torch.ops.kda_cache_vecnorm.reference(
                q, k, v, g, beta, state, idx, cu, 32, 7, 447)
        return torch.ops.kda_cache_team.prefill(
            q, k, v, g, beta, state, idx, cu, 32, 2, 8, 0, 0, 0, True)
    ref_output, _ = call("owner_mode8")
    ref_state = state.clone()
    parity = {}
    for arm in arms:
        output, _ = call(arm)
        parity[arm] = (bool(torch.equal(output, ref_output)),
                       bool(torch.equal(state, ref_state)))
        assert all(parity[arm]), (name, arm, parity[arm])
    for _ in range(4):
        for arm in arms:
            call(arm)
    rng = random.Random(5701 + args.rep * 17 + (0 if name == "old_layer0" else 1))
    rounds = []
    for step in range(30):
        order = list(arms)
        rng.shuffle(order)
        times = {}
        for arm in order:
            state.copy_(initial)
            evict.fill_((step * 3 + len(arm)) % 251)
            start = time.perf_counter_ns()
            if arm == "owner_mode8":
                output, returned = torch.ops.kda_cache_vecnorm.reference_output(
                    q, k, v, g, beta, state, idx, cu, 32, 8, 447, 0)
            elif arm == "owner_mode7":
                output, returned = torch.ops.kda_cache_vecnorm.reference(
                    q, k, v, g, beta, state, idx, cu, 32, 7, 447)
            else:
                output, returned = torch.ops.kda_cache_team.prefill(
                    q, k, v, g, beta, state, idx, cu, 32, 2, 8, 0, 0, 0, True)
            times[arm] = (time.perf_counter_ns() - start) / 1e6
            assert returned.data_ptr() == state.data_ptr()
            del output
        rounds.append({"order": order, "ms": times})
    medians = {arm: statistics.median(r["ms"][arm] for r in rounds) for arm in arms}
    ratios = {
        "owner8_over_team": statistics.median(
            r["ms"]["owner_mode8"] / r["ms"]["team_w8"] for r in rounds),
        "owner7_over_team": statistics.median(
            r["ms"]["owner_mode7"] / r["ms"]["team_w8"] for r in rounds),
        "mode7_over_mode8": statistics.median(
            r["ms"]["owner_mode7"] / r["ms"]["owner_mode8"] for r in rounds),
    }
    return {
        "trace_sha256": digest(OLD if name == "old_layer0" else REAL),
        "input_strides": {n: list(t.stride()) for n, t in
                          (("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta))},
        "gate_mean": float(g.mean()),
        "gate_min": float(g.min()),
        "gate_max": float(g.max()),
        "beta_mean": float(beta.mean()),
        "initial_active_state_rms": float(initial[int(idx[0])].square().mean().sqrt()),
        "parity": parity,
        "rounds": rounds,
        "medians_ms": medians,
        "ratios": ratios,
    }


result = {
    "complete": False,
    "cache_evict_bytes": 1 << 30,
    "rep": args.rep,
    "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "affinity": {"worker_cpus": list(worker_cpus), "worker_affinity_counts": list(worker_counts), "binding_map": binding_map},
    "binary_sha256": {
        "owner": digest(ROOT / ".cache/torch_extensions/kda_cache_vecnorm_20261201/kda_cache_vecnorm.so"),
        "team": digest(ROOT / ".cache/torch_extensions/kda_cache_team_only_e2e_20261201/kda_cache_team_only_e2e_20261201.so"),
    },
    "cases": {},
}
for name, maker in (("real_layer1_interleaved", make_real),):
    result["cases"][name] = run_case(name, maker())
    DEST.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print("RATIO_RECONCILE", args.rep, name,
          result["cases"][name]["medians_ms"],
          result["cases"][name]["ratios"], flush=True)
result["complete"] = True
result["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
result["pool_stats"] = dict(pool.stats())
pool.deactivate()
DEST.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print("RATIO_RECONCILE_COMPLETE", DEST, flush=True)
