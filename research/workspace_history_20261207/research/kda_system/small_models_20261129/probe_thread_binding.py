"""Diagnose SGLang CPU OpenMP binding and FP32 elementwise latency."""
import argparse
import collections
import json
import os
from pathlib import Path
import time

assert Path("/.dockerenv").exists()
parser = argparse.ArgumentParser()
parser.add_argument("--cores", type=int, choices=(16, 32, 48, 64), required=True)
parser.add_argument("--set-threads-first", action="store_true")
parser.add_argument("--fp8-mm", action="store_true")
parser.add_argument("--bf16-mm", action="store_true")
args = parser.parse_args()

import sys
sys.path.insert(0, "/workspace/research/kda_system")
from balanced_affinity import cpus_for
cpus = cpus_for(args.cores) if args.cores != 16 else cpus_for(32)[:16]
os.sched_setaffinity(0, cpus)
os.environ["OMP_NUM_THREADS"] = str(args.cores)
os.environ["MKL_NUM_THREADS"] = str(args.cores)
for key in ("OMP_PLACES", "OMP_PROC_BIND", "OMP_WAIT_POLICY"):
    os.environ.pop(key, None)

import torch
import sgl_kernel
torch.set_num_interop_threads(1)
if args.set_threads_first:
    torch.set_num_threads(args.cores)
mapping = torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str, cpus)))
def snapshot(label):
    counts = collections.Counter()
    pins = collections.Counter()
    for entry in Path("/proc/self/task").iterdir():
        affinity = os.sched_getaffinity(int(entry.name))
        counts[len(affinity)] += 1
        if len(affinity) == 1:
            pins[next(iter(affinity))] += 1
    x = torch.full((1024, 16, 128), 0.1, dtype=torch.float32)
    durations = []
    for _ in range(5):
        t0 = time.perf_counter_ns()
        x.sigmoid_()
        durations.append((time.perf_counter_ns() - t0) / 1e6)
    return {
        "label": label,
        "torch_threads": torch.get_num_threads(),
        "main_affinity": sorted(os.sched_getaffinity(0)),
        "thread_affinity_widths": dict(counts),
        "unique_pinned_cpus": len(pins),
        "max_threads_per_cpu": max(pins.values()),
        "pinned_cpu_counts": sorted(pins.items()),
        "sigmoid_ms": durations,
    }

record = {
    "cores_requested": args.cores,
    "set_threads_first": args.set_threads_first,
    "mapping_lines": mapping.splitlines()[:5],
    "snapshots": [snapshot("after_init")],
}
if args.bf16_mm:
    a = torch.full((1024, 1536), 0.1, dtype=torch.bfloat16)
    b = torch.full((1536, 2048), 0.1, dtype=torch.bfloat16)
    t0 = time.perf_counter_ns()
    torch.mm(a, b)
    record["bf16_mm_ms"] = (time.perf_counter_ns() - t0) / 1e6
    record["snapshots"].append(snapshot("after_bf16_mm"))
if args.fp8_mm:
    a = torch.full((1024, 1536), 0.1, dtype=torch.bfloat16)
    w = torch.full((2048, 1536), 0.1, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    scales = torch.ones((16, 12), dtype=torch.float32)
    t0 = time.perf_counter_ns()
    output = torch.ops.sgl_kernel.fp8_scaled_mm_cpu(
        a, w, scales, [128, 128], None, torch.bfloat16, False
    )
    record["fp8_mm_ms"] = (time.perf_counter_ns() - t0) / 1e6
    record["fp8_output"] = {"shape": list(output.shape), "dtype": str(output.dtype)}
    record["snapshots"].append(snapshot("after_fp8_mm"))
print(json.dumps(record, indent=2))
