"""Matched allocation-only prefill audit on captured A3B operands in Docker."""
from pathlib import Path
import argparse
import hashlib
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
libs = {
    "gpu_port": root / ".cache/torch_extensions/kda_gpu_port_v5_20261111/kda_gpu_port_v5.so",
    "scratch_reuse": root / ".cache/torch_extensions/kda_gpu_port_v5_scratch_reuse_20261130/kda_gpu_port_v5_scratch_reuse.so",
    "amx_candidate": root / ".cache/torch_extensions/kda_cache_20261111/kda_cache.so",
}
for lib in libs.values():
    torch.ops.load_library(str(lib))
affinity = verify(64, cpus)
trace_path = root / "reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
trace = torch.load(trace_path, weights_only=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rng = random.Random(20261130 + args.rep)
cases = []
for length in (326, 1286, 6843):
    ix = torch.arange(length) % trace["q"].shape[0]
    q, k, v, g, beta = [trace[name][ix].contiguous() for name in ("q", "k", "v", "g", "beta")]
    assert q.shape == (length, 32, 128)
    idx = torch.tensor([0], dtype=torch.int32)
    cu = torch.tensor([0, length], dtype=torch.int32)
    initial = torch.zeros(3, 32, 128, 128)
    state = initial.clone()
    def reset():
        state.copy_(initial)
    def gpu():
        return torch.ops.kda_gpu_port_v5.core(q, k, v, g, beta, state, idx, cu, 64, True, True)
    def cached():
        return torch.ops.kda_gpu_port_v5_scratch_reuse.core(q, k, v, g, beta, state, idx, cu, 64, True, True)
    def amx():
        return torch.ops.kda_cache.reference(q, k, v, g, beta, state, idx, cu, 64, 7, 447)
    arms = {"gpu_A": gpu, "gpu_B": gpu, "cached": cached, "amx_C64": amx}
    reset()
    ref_out = gpu()[0].clone()
    ref_state = state.clone()
    checks = {}
    for name, fn in arms.items():
        reset()
        out, returned = fn()
        assert returned.data_ptr() == state.data_ptr()
        delta_out = out.float() - ref_out.float()
        delta_state = state - ref_state
        out_err = float(delta_out.square().mean().sqrt() / ref_out.float().square().mean().sqrt().clamp_min(1e-12))
        state_err = float(delta_state.square().mean().sqrt() / ref_state.square().mean().sqrt().clamp_min(1e-12))
        if name == "cached":
            assert torch.equal(out, ref_out) and torch.equal(state, ref_state)
        else:
            assert out_err < 0.03 and state_err < 0.03, (name, out_err, state_err)
        checks[name] = {"bitwise_output": bool(torch.equal(out, ref_out)),
                        "bitwise_state": bool(torch.equal(state, ref_state)),
                        "output_nrms": out_err, "state_nrms": state_err}
    # Shape-specific warmup faults the persistent workspace and each worker cache
    # before any trial. Reset and input construction remain outside the clock.
    for fn in arms.values():
        for _ in range(3):
            reset()
            fn()
    trials = []
    for trial in range(20):
        order = list(arms)
        rng.shuffle(order)
        sample = {"order": order, "ms": {}, "minor_faults": {}}
        for name in order:
            reset()
            before = resource.getrusage(resource.RUSAGE_SELF)
            start = time.perf_counter_ns()
            arms[name]()
            end = time.perf_counter_ns()
            after = resource.getrusage(resource.RUSAGE_SELF)
            sample["ms"][name] = (end - start) / 1e6
            sample["minor_faults"][name] = after.ru_minflt - before.ru_minflt
        trials.append(sample)
    med = {name: statistics.median(x["ms"][name] for x in trials) for name in arms}
    aa = max(med["gpu_A"], med["gpu_B"]) / min(med["gpu_A"], med["gpu_B"]) - 1
    cases.append({"length": length, "checks": checks, "trials": trials,
                  "median_ms": med, "AA_deviation": aa, "AA_pass_5pct": aa <= 0.05,
                  "cached_vs_gpu_mean": (med["gpu_A"] + med["gpu_B"]) / (2 * med["cached"])})
    print("CASE", args.rep, length, {k: round(v, 4) for k, v in med.items()},
          "AA", round(aa, 4), flush=True)
receipt = {"complete": True, "rep": args.rep, "source_sha256": {
    "baseline": sha(root / "research/kda_system/gpu_naive_port_v5_20261111/kda_gpu_port_v5.cpp"),
    "scratch_reuse": sha(root / "research/kda_system/core_alloc_audit_20261130/kda_gpu_port_v5_scratch_reuse.cpp"),
    "amx_candidate": sha(root / "research/kda_system/cache_tuning_20261111/kda_cache.cpp"),
}, "binary_sha256": {name: sha(path) for name, path in libs.items()},
"trace_sha256": sha(trace_path), "affinity": affinity, "torch_version": torch.__version__,
"cases": cases}
out = root / "reports/kda_system/core_alloc_audit_20261130"
out.mkdir(parents=True, exist_ok=True)
(out / f"rep{args.rep}.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("COMPLETE", args.rep, flush=True)
