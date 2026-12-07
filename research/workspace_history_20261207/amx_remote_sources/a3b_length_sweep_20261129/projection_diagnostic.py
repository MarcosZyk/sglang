"""Shape-matched AMX projection microbenchmark; run only in amx-a3b-bench Docker."""
import json
import os
from pathlib import Path
import statistics
import sys
import time

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
sys.path.insert(0, str(ROOT / "research/kda_system"))
from balanced_affinity import configure, verify
cpus = configure(64)
os.sched_setaffinity(0, cpus)

import torch
import sgl_kernel

torch.set_num_threads(64)
torch.set_num_interop_threads(1)
torch.manual_seed(20261129)

K = 2304
N = 12576
FG_OFFSET = 3 * 32 * 128 + 32
OUT = 32 * 128
lengths = (1024, 2048, 4096)
w = torch.randn(N, K, dtype=torch.bfloat16)
packed = torch.ops.sgl_kernel.convert_weight_packed(w)
w_fg = torch.randn(2, OUT, 128, dtype=torch.bfloat16)
w_fg_t = w_fg.transpose(-1, -2)
x = {n: torch.randn(n, K, dtype=torch.bfloat16) for n in lengths}
results = {n: {"fused_amx": [], "fg_bmm": [], "total": []} for n in lengths}

with torch.inference_mode():
    for warm in range(3):
        for n in lengths if warm % 2 == 0 else tuple(reversed(lengths)):
            y = torch.ops.sgl_kernel.weight_packed_linear(x[n], packed, None, True)
            fg = y[:, FG_OFFSET:].view(n, 2, 128).transpose(0, 1)
            z = torch.bmm(fg, w_fg_t)
            assert z.shape == (2, n, OUT)
    for rep in range(8):
        for n in lengths if rep % 2 == 0 else tuple(reversed(lengths)):
            start = time.perf_counter_ns()
            y = torch.ops.sgl_kernel.weight_packed_linear(x[n], packed, None, True)
            middle = time.perf_counter_ns()
            fg = y[:, FG_OFFSET:].view(n, 2, 128).transpose(0, 1)
            z = torch.bmm(fg, w_fg_t)
            end = time.perf_counter_ns()
            assert z.shape == (2, n, OUT)
            results[n]["fused_amx"].append((middle-start)/1e6)
            results[n]["fg_bmm"].append((end-middle)/1e6)
            results[n]["total"].append((end-start)/1e6)

summary = {str(n): {key: {
    "median_ms": statistics.median(vals),
    "min_ms": min(vals),
    "max_ms": max(vals),
    "samples_ms": vals,
} for key, vals in stages.items()} for n, stages in results.items()}
print(json.dumps({
    "scope": "A3B layer 1 input projection shapes, synthetic BF16 data",
    "fused_weight_shape": [N, K],
    "fg_weight_shape": [2, OUT, 128],
    "cores": 64,
    "affinity": verify(64, cpus),
    "summary": summary,
}, indent=2), flush=True)
