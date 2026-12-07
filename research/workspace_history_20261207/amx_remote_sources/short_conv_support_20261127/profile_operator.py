"""Stage profile for the existing direct FP32-weight short convolution; Docker only."""
from pathlib import Path
import json
import statistics
import sys
import time

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
sys.path.insert(0, str(ROOT / "research/kda_system"))
from balanced_affinity import configure, verify
cpus = configure(64)

import torch
from torch.profiler import ProfilerActivity, profile

torch.set_num_threads(64)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
verify(64, cpus)
receipt = json.loads((ROOT / ".cache/torch_extensions/kda_short_conv_20261127/receipt.json").read_text())
torch.ops.load_library(str(ROOT / receipt["binary"]))
torch.manual_seed(20261127)
C, W, B, T = 12288, 4, 4, 4096
src = (torch.randn(T, C) * 0.2).to(torch.bfloat16).T
x = torch.empty_strided((C, T), (1, C + 288), dtype=torch.bfloat16)
x.copy_(src)
weight = (torch.randn(C, W) * 0.1).T.contiguous()
bias = torch.empty(0, dtype=torch.float32)
states = torch.zeros((B, W - 1, C), dtype=torch.bfloat16).transpose(-1, -2)
initial = torch.zeros(B, dtype=torch.bool)
indices = torch.arange(B, dtype=torch.int32)
starts = torch.tensor([0, 1024, 2048, 3072, 4096], dtype=torch.int32)

def direct():
    return torch.ops.kda_short_conv.prefill(x, weight, bias, states, initial, indices, starts, 64)

for _ in range(4):
    y = direct()
times = []
for _ in range(8):
    start = time.perf_counter_ns()
    y = direct()
    times.append((time.perf_counter_ns() - start) / 1e6)
raw = torch.empty((T, C), dtype=torch.float32)
for _ in range(4):
    torch.nn.functional.silu(raw, inplace=True)
    raw.to(torch.bfloat16)
silu_times, cast_times = [], []
for _ in range(8):
    start = time.perf_counter_ns()
    torch.nn.functional.silu(raw, inplace=True)
    mid = time.perf_counter_ns()
    raw.to(torch.bfloat16)
    end = time.perf_counter_ns()
    silu_times.append((mid - start) / 1e6)
    cast_times.append((end - mid) / 1e6)
print(json.dumps({
    "shape": [T, C], "input_stride": x.stride(1),
    "direct_ms_median": statistics.median(times),
    "separate_silu_ms_median": statistics.median(silu_times),
    "separate_bf16_cast_ms_median": statistics.median(cast_times),
}, indent=2), flush=True)
with profile(activities=[ProfilerActivity.CPU]) as prof:
    y = direct()
print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=18), flush=True)
