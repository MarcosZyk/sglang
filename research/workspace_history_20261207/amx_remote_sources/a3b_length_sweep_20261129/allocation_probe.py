"""Probe A3B projection's AMX GEMM, f/g BMM and output cleanup in Docker."""
import json
import os
from pathlib import Path
import resource
import statistics
import sys
import time

assert Path("/.dockerenv").exists()
sys.path.insert(0, "/workspace/research/kda_system")
from balanced_affinity import configure, verify
cpus = configure(64)
os.sched_setaffinity(0, cpus)

import torch
import sgl_kernel

torch.set_num_threads(64)
torch.set_num_interop_threads(1)
torch.manual_seed(20261129)
K, N, H, D = 2304, 12576, 32, 128
FG_OFFSET = 3*H*D + H
lengths = (1024, 2048, 4096)
packed = torch.ops.sgl_kernel.convert_weight_packed(
    torch.randn(N, K, dtype=torch.bfloat16)
)
fg_weight = torch.randn(2, H*D, D, dtype=torch.bfloat16).transpose(-1, -2)
inputs = {n: torch.randn(n, K, dtype=torch.bfloat16) for n in lengths}

def faults():
    x = resource.getrusage(resource.RUSAGE_SELF)
    return x.ru_minflt, x.ru_majflt

def one(n):
    f0 = faults()
    t0 = time.perf_counter_ns()
    y = torch.ops.sgl_kernel.weight_packed_linear(inputs[n], packed, None, True)
    t1 = time.perf_counter_ns()
    f1 = faults()
    fg = y[:, FG_OFFSET:].view(n, 2, D).transpose(0, 1)
    z = torch.bmm(fg, fg_weight)
    t2 = time.perf_counter_ns()
    f2 = faults()
    assert z.shape == (2, n, H*D)
    del z, fg, y
    t3 = time.perf_counter_ns()
    f3 = faults()
    return {
        "amx_ms": (t1-t0)/1e6,
        "bmm_ms": (t2-t1)/1e6,
        "cleanup_ms": (t3-t2)/1e6,
        "amx_minflt": f1[0]-f0[0],
        "bmm_minflt": f2[0]-f1[0],
        "cleanup_minflt": f3[0]-f2[0],
        "amx_majflt": f1[1]-f0[1],
        "bmm_majflt": f2[1]-f1[1],
    }

with torch.inference_mode():
    for i in range(3):
        for n in lengths if i % 2 == 0 else tuple(reversed(lengths)):
            one(n)
    samples = {n: [] for n in lengths}
    for i in range(12):
        for n in lengths if i % 2 == 0 else tuple(reversed(lengths)):
            samples[n].append(one(n))
summary = {
    str(n): {
        key: {
            "median": statistics.median(x[key] for x in rows),
            "min": min(x[key] for x in rows),
            "max": max(x[key] for x in rows),
        }
        for key in rows[0]
    }
    for n, rows in samples.items()
}
print(json.dumps({
    "scope": "Synthetic shape-matched A3B BF16 projection; no full model",
    "malloc_mmap_threshold": os.environ.get("MALLOC_MMAP_THRESHOLD_"),
    "fused_weight_shape": [N, K],
    "fg_weight_shape": [2, H*D, D],
    "affinity": verify(64, cpus),
    "summary": summary,
    "samples": samples,
}, indent=2), flush=True)
