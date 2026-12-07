"""Owner/team core clocks inside the complete KDA graph on real A3B layer1 inputs."""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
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
DEST = OUT / f"rep{args.rep}_graph_idle.json"
assert not DEST.exists(), DEST
TRACE = (ROOT / "reports/kda_system/cooperative_head_20261130/fused_gate_20261201" /
         "capture_20261201T021443Z/raw_a3b_layer1_4096.pt")
sys.path.insert(0, str(ROOT / "research/kda_system"))
from balanced_affinity import configure, verify
cpus = configure(64)
import torch
torch.set_grad_enabled(False)
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
for rel in (
    ".cache/torch_extensions/kda_short_conv_20261127/kda_short_conv_20261127.so",
    ".cache/torch_extensions/kda_short_conv_fused_v2_20261128/kda_short_conv_fused_v2_20261128.so",
    ".cache/torch_extensions/kda_gpu_port_v7_20261201/kda_gpu_port_v7.so",
    ".cache/torch_extensions/kda_cache_vecnorm_20261201/kda_cache_vecnorm.so",
    ".cache/torch_extensions/kda_cache_team_only_e2e_20261201/kda_cache_team_only_e2e_20261201.so",
    ".cache/torch_extensions/kda_graph_coop_e2e_20261201/kda_graph_coop_e2e_20261201.so",
):
    torch.ops.load_library(str(ROOT / rel))
data = torch.load(TRACE, map_location="cpu", weights_only=False)
mixed = data["mixed_qkv"]
T, H = data["q"].shape[:2]
assert T == 4096 and H == 32
torch.ops.kda_graph_coop_e2e.reserve_forward_workspace(mixed, T, H)
pool_so = ROOT / ".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so"
spec = importlib.util.spec_from_file_location("cpu_activation_pool_20261129", pool_so)
pool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pool)
assert pool.install(1 << 20, 512 << 20)
assert pool.reserve(T * H * 128 * 2, 6)
pool.activate()
arms = {"owner_a": 1, "owner_b": 1, "team": 2}
conv_states = {name: data["initial_conv_state"].clone() for name in arms}
kda_states = {name: data["initial_state"].clone() for name in arms}


def call(name):
    conv, state = conv_states[name], kda_states[name]
    conv.copy_(data["initial_conv_state"])
    state.copy_(data["initial_state"])
    return torch.ops.kda_graph_coop_e2e.forward(
        mixed, data["raw_gate"], data["raw_beta"], data["raw_norm_gate"],
        data["conv_weight"], data["conv_bias"], data["A_log"], data["dt_bias"],
        data["norm_weight"], data["norm_bias"], conv, state,
        data["idx"], data["cu"], data["prefix"],
        data["lower_bound"], data["norm_eps"], False, arms[name], True)


reference, _ = call("owner_a")
parity = {}
for name in arms:
    output, times = call(name)
    parity[name] = {
        "output": bool(torch.equal(output, reference)),
        "conv_state": bool(torch.equal(conv_states[name], conv_states["owner_a"])),
        "kda_state": bool(torch.equal(kda_states[name], kda_states["owner_a"])),
    }
    assert all(parity[name].values()) and times.numel() == 5, (name, parity[name])
for _ in range(4):
    for name in arms:
        call(name)
rng = random.Random(7911 + 17 * args.rep)
rounds = []
for step in range(30):
    order = list(arms)
    rng.shuffle(order)
    row = {"order": order, "wall_ms": {}, "phases_ms": {}}
    for name in order:
        time.sleep(0.02)
        start = time.perf_counter_ns()
        output, times = call(name)
        row["wall_ms"][name] = (time.perf_counter_ns() - start) / 1e6
        row["phases_ms"][name] = times.tolist()
        del output
    rounds.append(row)
medians = {
    name: {
        "wall_ms": statistics.median(r["wall_ms"][name] for r in rounds),
        "core_ms": statistics.median(r["phases_ms"][name][3] for r in rounds),
        "conv_ms": statistics.median(r["phases_ms"][name][1] for r in rounds),
        "gate_ms": statistics.median(r["phases_ms"][name][2] for r in rounds),
        "norm_ms": statistics.median(r["phases_ms"][name][4] for r in rounds),
    }
    for name in arms
}
owner = [(r["phases_ms"]["owner_a"][3] + r["phases_ms"]["owner_b"][3]) / 2
         for r in rounds]
ratios = {
    "core_owner_over_team": statistics.median(
        a / r["phases_ms"]["team"][3] for a, r in zip(owner, rounds)),
    "wall_owner_over_team": statistics.median(
        ((r["wall_ms"]["owner_a"] + r["wall_ms"]["owner_b"]) / 2) /
        r["wall_ms"]["team"] for r in rounds),
    "owner_core_AA_abs_pct": statistics.median(
        abs(r["phases_ms"]["owner_a"][3] - r["phases_ms"]["owner_b"][3]) /
        ((r["phases_ms"]["owner_a"][3] + r["phases_ms"]["owner_b"][3]) / 2) * 100
        for r in rounds),
}
result = {
    "complete": True,
    "rep": args.rep,
    "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "trace_sha256": hashlib.sha256(TRACE.read_bytes()).hexdigest(),
    "affinity": verify(64, cpus),
    "parity": parity,
    "medians": medians,
    "ratios": ratios,
    "rounds": rounds,
}
pool.deactivate()
DEST.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print("RATIO_GRAPH_COMPLETE", args.rep, medians, ratios, flush=True)
