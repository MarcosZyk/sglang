"""Paired, unprofiled replay plus separate observers on captured A3B layer1."""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import math
import os
import random
import statistics
import sys
import time

assert Path("/.dockerenv").exists()
parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--rounds", type=int, default=20)
parser.add_argument("--profiles", type=int, default=4)
args = parser.parse_args()
ROOT = Path("/workspace")
OUT = ROOT / "reports/kda_system/intra_head_diagnosis_20261201"
OUT.mkdir(parents=True, exist_ok=True)
DEST = OUT / f"replay_seed{args.seed}.json"
assert not DEST.exists(), DEST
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
binding = torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str, cpus)))
DIAG = ROOT / ".cache/torch_extensions/kda_head_diagnostic_20261201"
ORIGINAL = ROOT / ".cache/torch_extensions/kda_cache_team_only_e2e_20261201/kda_cache_team_only_e2e_20261201.so"
torch.ops.load_library(str(DIAG / "kda_head_diagnostic_20261201.so"))
torch.ops.load_library(str(ORIGINAL))
pool_so = ROOT / ".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so"
spec = importlib.util.spec_from_file_location("cpu_activation_pool_20261129", pool_so)
pool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pool)
assert pool.install(1 << 20, 512 << 20)
assert pool.reserve(4096 * 32 * 128 * 2, 8)
pool.activate()
TRACE = (ROOT / "reports/kda_system/cooperative_head_20261130/fused_gate_20261201"
         / "capture_20261201T021443Z/raw_a3b_layer1_4096.pt")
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
cu = data["cu"].to(torch.int32).contiguous()
CONFIGS = {
    "O1": (1, 1, 1), "O8": (1, 8, 2),
    "A1": (2, 1, 1), "A8": (2, 8, 2),
    "T2": (2, 2, 0), "T4": (2, 4, 0),
    "T8": (2, 8, 0), "T16": (2, 16, 0),
}
rng = random.Random(args.seed)
validations = []

# Check every batching/window arm on full-length and partial-window inputs.
for length in (33, 255, 257, 4096):
    bounds = torch.tensor([0, length], dtype=torch.int32)
    ref_state = initial.clone()
    ref_out, _ = torch.ops.kda_cache_team.prefill(
        q[:length], k[:length], v[:length], gate[:length], beta[:length],
        ref_state, indices, bounds, 32, 2, 8, 0, 0, 0, True)
    for arm, (pv, window, mode) in CONFIGS.items():
        test_state = initial.clone()
        out, returned = torch.ops.kda_head_diagnostic.prefill(
            q[:length], k[:length], v[:length], gate[:length], beta[:length],
            test_state, indices, bounds, 32, pv, window, 0, mode, 0, True)
        assert returned.data_ptr() == test_state.data_ptr()
        assert torch.equal(out, ref_out) and torch.equal(test_state, ref_state), (length, arm)
        validations.append({"length": length, "arm": arm, "output_exact": True, "state_exact": True})

PROFILE_COLUMNS = [
    "cpu", "domain", "team", "rank", "prep_ms", "consume_ms", "wait_ms",
    "loop_ms", "affinity_count", "thread_cpu_ms", "prep_cpu_ms",
    "consume_cpu_ms", "wait_cpu_ms", "prep_calls", "consume_calls", "prepared_bytes",
]


def measure(arm, idle=False, profile=False):
    state.copy_(initial)
    if idle:
        time.sleep(0.020)
    pv, window, mode = CONFIGS[arm]
    op = torch.ops.kda_head_diagnostic.profile_prefill if profile else torch.ops.kda_head_diagnostic.prefill
    c0 = time.process_time_ns()
    t0 = time.perf_counter_ns()
    result = op(q, k, v, gate, beta, state, indices, cu, 32, pv, window, 0, mode, 0, True)
    wall = (time.perf_counter_ns() - t0) / 1e6
    cpu = (time.process_time_ns() - c0) / 1e6
    assert result[1].data_ptr() == state.data_ptr()
    row = {"wall_ms": wall, "process_cpu_ms": cpu}
    if profile:
        workers = result[2].tolist()
        assert sorted(int(x[0]) for x in workers) == sorted(cpus)
        assert all(x[8] == 1 for x in workers)
        active = [x for x in workers if x[14] > 0]
        critical = max(active, key=lambda x: x[7])
        row.update(workers=workers, critical=dict(zip(PROFILE_COLUMNS, critical)),
                   prep_sum_ms=sum(x[4] for x in active),
                   consume_sum_ms=sum(x[5] for x in active),
                   wait_sum_ms=sum(x[6] for x in active),
                   thread_cpu_sum_ms=sum(x[9] for x in active),
                   loop_max_ms=critical[7],
                   launch_tail_ms=wall-critical[7],
                   wall_minus_cpu_max_ms=max(x[7]-x[9] for x in active))
    del result
    return row


for arm in CONFIGS:
    for _ in range(4):
        measure(arm)
windows = []
for condition in ("warm", "idle20"):
    idle = condition == "idle20"
    for step in range(args.rounds):
        order = list(CONFIGS)
        rng.shuffle(order)
        for arm in order:
            # Same implementation before and after the candidate.
            base = "O1" if arm == "O8" else "A1"
            labels = [base, arm, base]
            if step % 2:
                labels = [arm, base, base]
            samples = [measure(label, idle) for label in labels]
            base_rows = [row for label, row in zip(labels, samples) if label == base]
            arm_rows = [row for label, row in zip(labels, samples) if label == arm]
            if arm == base:
                base_rows = [samples[0], samples[2]]
                arm_rows = [samples[1]]
            baseline = statistics.mean(x["wall_ms"] for x in base_rows)
            candidate = statistics.mean(x["wall_ms"] for x in arm_rows)
            aa = abs(base_rows[0]["wall_ms"]-base_rows[1]["wall_ms"])/baseline
            windows.append({
                "condition": condition, "step": step, "arm": arm, "baseline": base,
                "order": labels, "samples": samples, "speedup": baseline/candidate,
                "aa": aa, "baseline_ms": baseline, "candidate_ms": candidate,
            })
    print("REPLAY_CONDITION_DONE", args.seed, condition, flush=True)
profiles = []
for condition in ("warm", "idle20"):
    for step in range(args.profiles):
        order = ["O1", "O8", "A1", "A8", "T8"]
        rng.shuffle(order)
        for arm in order:
            row = measure(arm, condition == "idle20", True)
            row.update(condition=condition, arm=arm, step=step)
            profiles.append(row)
summaries = {}
for condition in ("warm", "idle20"):
    summaries[condition] = {}
    for arm in CONFIGS:
        rows = [x for x in windows if x["condition"] == condition and x["arm"] == arm]
        summaries[condition][arm] = {
            "wall_ms": statistics.median(x["candidate_ms"] for x in rows),
            "baseline_ms": statistics.median(x["baseline_ms"] for x in rows),
            "paired_speedup_median": statistics.median(x["speedup"] for x in rows),
            "aa_max": max(x["aa"] for x in rows),
            "aa_median": statistics.median(x["aa"] for x in rows),
            "n": len(rows),
        }
result = {
    "complete": True, "seed": args.seed,
    "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "scope": "captured layer1 core replay; excludes model forward; not seven-metric serving",
    "trace_sha256": hashlib.sha256(TRACE.read_bytes()).hexdigest(),
    "original_binary_sha256": hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(),
    "build_receipt": json.loads((DIAG / "receipt.json").read_text()),
    "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "image_id": "sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503",
    "binding": binding, "cpus": cpus, "qkv_strides": [list(x.stride()) for x in (q, k, v)],
    "configs": CONFIGS, "validations": validations, "summary": summaries,
    "windows": windows, "profile_columns": PROFILE_COLUMNS, "profiles": profiles,
    "limitations": ["observer CPU clocks perturb short phases",
                    "CPU affinity does not reserve host CPUs",
                    "idle20 is an intervention, not a model-forward simulation"],
}
DEST.write_text(json.dumps(result, indent=2)+"\n")
pool.deactivate()
print("REPLAY_COMPLETE", args.seed, json.dumps(summaries), flush=True)
