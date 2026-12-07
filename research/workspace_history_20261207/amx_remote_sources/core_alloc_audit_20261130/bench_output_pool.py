"""Isolate common fresh-output page faults from KDA dataflow costs."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import random
import resource
import statistics
import sys
import time

assert Path("/.dockerenv").exists()
ap = argparse.ArgumentParser()
ap.add_argument("--rep", type=int, required=True)
args = ap.parse_args()
root = Path("/workspace")
sys.path.insert(0, str(root / "research/kda_system"))
from balanced_affinity import configure, verify
cpus = configure(64)

import torch
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
pool_so = root / ".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so"
spec = importlib.util.spec_from_file_location("cpu_activation_pool_20261129", pool_so)
pool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pool)
assert pool.install(1 << 20, 2 << 30)
baseline_so = root / ".cache/torch_extensions/kda_gpu_port_v5_20261111/kda_gpu_port_v5.so"
amx_so = root / ".cache/torch_extensions/kda_cache_20261111/kda_cache.so"
torch.ops.load_library(str(baseline_so))
torch.ops.load_library(str(amx_so))
affinity = verify(64, cpus)
trace_path = root / "reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
trace = torch.load(trace_path, weights_only=True)
length = 6843
ix = torch.arange(length) % trace["q"].shape[0]
q, k, v, g, beta = [trace[name][ix].contiguous() for name in ("q", "k", "v", "g", "beta")]
idx = torch.tensor([0], dtype=torch.int32)
cu = torch.tensor([0, length], dtype=torch.int32)
initial = torch.zeros(3, 32, 128, 128)
state = initial.clone()
output_bytes = q.numel() * q.element_size()
reserved = pool.reserve(output_bytes, 1)
def reset():
    state.copy_(initial)
def gpu():
    return torch.ops.kda_gpu_port_v5.core(q, k, v, g, beta, state, idx, cu, 64, True, True)
def amx():
    return torch.ops.kda_cache.reference(q, k, v, g, beta, state, idx, cu, 64, 7, 447)
def invoke(fn, pooled):
    if pooled:
        pool.activate()
    try:
        return fn()
    finally:
        if pooled:
            pool.deactivate()
reset()
reference = gpu()[0].clone()
reference_state = state.clone()
checks = {}
for name, fn in (("gpu", gpu), ("amx", amx)):
    for pooled in (False, True):
        reset()
        result, alias = invoke(fn, pooled)
        assert alias.data_ptr() == state.data_ptr()
        if name == "gpu":
            assert torch.equal(result, reference) and torch.equal(state, reference_state)
        else:
            oe = float((result.float() - reference.float()).square().mean().sqrt() / reference.float().square().mean().sqrt().clamp_min(1e-12))
            se = float((state - reference_state).square().mean().sqrt() / reference_state.square().mean().sqrt().clamp_min(1e-12))
            assert oe < 0.03 and se < 0.03, (oe, se)
        checks[f"{name}_{'pool' if pooled else 'default'}"] = {"bitwise_vs_gpu": bool(torch.equal(result, reference))}
del result
arms = {
    "gpu_default_A": (gpu, False),
    "gpu_default_B": (gpu, False),
    "gpu_pool_A": (gpu, True),
    "gpu_pool_B": (gpu, True),
    "amx_default": (amx, False),
    "amx_pool": (amx, True),
}
for fn, pooled in arms.values():
    for _ in range(3):
        reset()
        invoke(fn, pooled)
rng = random.Random(20261130 + args.rep)
trials = []
for trial in range(20):
    order = list(arms)
    rng.shuffle(order)
    sample = {"order": order, "ms": {}, "minor_faults": {}, "pool_hits": {}, "pool_misses": {}}
    for name in order:
        reset()
        fn, pooled = arms[name]
        if pooled:
            pool.activate()
        try:
            before = resource.getrusage(resource.RUSAGE_SELF)
            old = pool.stats()
            start = time.perf_counter_ns()
            fn()
            end = time.perf_counter_ns()
            after = resource.getrusage(resource.RUSAGE_SELF)
            new = pool.stats()
        finally:
            if pooled:
                pool.deactivate()
        sample["ms"][name] = (end - start) / 1e6
        sample["minor_faults"][name] = after.ru_minflt - before.ru_minflt
        sample["pool_hits"][name] = new["hits"] - old["hits"]
        sample["pool_misses"][name] = new["misses"] - old["misses"]
    trials.append(sample)
med = {name: statistics.median(x["ms"][name] for x in trials) for name in arms}
aa = {}
for prefix in ("gpu_default", "gpu_pool"):
    a, b = med[prefix + "_A"], med[prefix + "_B"]
    aa[prefix] = max(a, b) / min(a, b) - 1
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
receipt = {
    "complete": True, "rep": args.rep, "length": length, "output_bytes": output_bytes,
    "reserved_bytes": reserved, "checks": checks, "median_ms": med,
    "AA_deviation": aa, "AA_pass_5pct": all(x <= 0.05 for x in aa.values()),
    "trials": trials, "pool_stats": pool.stats(), "affinity": affinity,
    "trace_sha256": sha(trace_path),
    "binary_sha256": {"gpu": sha(baseline_so), "amx": sha(amx_so), "pool": sha(pool_so)},
}
out = root / "reports/kda_system/core_alloc_audit_20261130"
out.mkdir(parents=True, exist_ok=True)
(out / f"pool_rep{args.rep}.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("POOL_CASE", args.rep, {k: round(v, 4) for k, v in med.items()},
      "AA", {k: round(v, 4) for k, v in aa.items()}, flush=True)
