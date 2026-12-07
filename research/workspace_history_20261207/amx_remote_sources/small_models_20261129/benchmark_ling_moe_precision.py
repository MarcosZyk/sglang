"""Same-shape FP8 versus BF16 SGLang CPU MoE diagnostic for Ling layer 1."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import sys
import time

assert Path("/.dockerenv").exists()
parser = argparse.ArgumentParser()
parser.add_argument("--output", required=True)
parser.add_argument("--reps", type=int, default=10)
parser.add_argument("--warmups", type=int, default=3)
parser.add_argument("--profile-alloc", action="store_true")
args = parser.parse_args()
assert 3 <= args.reps <= 30 and 1 <= args.warmups <= 10

sys.path.insert(0, "/workspace/research/kda_system")
from balanced_affinity import cpus_for
cpus = cpus_for(64)
os.sched_setaffinity(0, cpus)
os.environ["OMP_NUM_THREADS"] = "64"
os.environ["MKL_NUM_THREADS"] = "64"
for key in ("OMP_PLACES", "OMP_PROC_BIND", "OMP_WAIT_POLICY"):
    os.environ.pop(key, None)

import torch
import sgl_kernel

torch.set_num_interop_threads(1)
torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str, cpus)))

M, K, N, E, TOPK = 1024, 1536, 512, 128, 8
hidden = torch.full((M, K), 0.0078125, dtype=torch.bfloat16)
routes = (
    torch.arange(M, dtype=torch.int32).unsqueeze(1) * TOPK
    + torch.arange(TOPK, dtype=torch.int32).unsqueeze(0)
) % E
router_weights = torch.full((M, TOPK), 1.0 / TOPK, dtype=torch.float32)

# The two paths receive identical numerical weights. Packing is model-load
# preparation and occurs before timing, matching SGLang's is_vnni=True path.
w13_fp8 = torch.full((E, 2 * N, K), 0.0625, dtype=torch.float8_e4m3fn)
w2_fp8 = torch.full((E, K, N), 0.0625, dtype=torch.float8_e4m3fn)
w13_bf16 = w13_fp8.to(torch.bfloat16)
w2_bf16 = w2_fp8.to(torch.bfloat16)
p13_fp8 = torch.ops.sgl_kernel.convert_weight_packed(w13_fp8)
p2_fp8 = torch.ops.sgl_kernel.convert_weight_packed(w2_fp8)
p13_bf16 = torch.ops.sgl_kernel.convert_weight_packed(w13_bf16)
p2_bf16 = torch.ops.sgl_kernel.convert_weight_packed(w2_bf16)
s13 = torch.ones((E, 2 * N // 128, K // 128), dtype=torch.float32)
s2 = torch.ones((E, K // 128, N // 128), dtype=torch.float32)


def run(precision):
    if precision == "fp8":
        return torch.ops.sgl_kernel.fused_experts_cpu(
            hidden, p13_fp8, p2_fp8, router_weights, routes,
            False, 2, s13, s2, None, None, [128, 128],
            None, None, None, None, True, "silu",
        )
    return torch.ops.sgl_kernel.fused_experts_cpu(
        hidden, p13_bf16, p2_bf16, router_weights, routes,
        False, 0, None, None, None, None, None,
        None, None, None, None, True, "silu",
    )

for _ in range(args.warmups):
    fp8_out = run("fp8")
    bf16_out = run("bf16")
diff = (fp8_out.float() - bf16_out.float()).abs()
results = {"fp8": [], "bf16": []}
for rep in range(args.reps):
    order = ("fp8", "bf16") if rep % 2 == 0 else ("bf16", "fp8")
    for precision in order:
        t0 = time.perf_counter_ns()
        run(precision)
        results[precision].append((time.perf_counter_ns() - t0) / 1e6)

body = {
    "scope": "synthetic values, Ling layer-1 exact MoE dimensions, balanced top-8 routing",
    "configuration": {"M": M, "K": K, "N": N, "E": E, "topk": TOPK,
                      "cores": 64, "warmups": args.warmups, "reps": args.reps,
                      "weights_packed_before_timing": True, "is_vnni": True},
    "cpu_bf16_and_fp8_paths": "sgl_kernel.fused_experts_cpu, BF16=0, FP8_W8A16=2",
    "weight_bytes": {
        "bf16": w13_bf16.numel() * w13_bf16.element_size()
                + w2_bf16.numel() * w2_bf16.element_size(),
        "fp8": w13_fp8.numel() * w13_fp8.element_size()
               + w2_fp8.numel() * w2_fp8.element_size(),
    },
    "output_diff": {"max_abs": float(diff.max()), "mean_abs": float(diff.mean())},
    "samples_ms": results,
    "median_ms": {key: median(values) for key, values in results.items()},
}
body["bf16_over_fp8"] = body["median_ms"]["bf16"] / body["median_ms"]["fp8"]
if args.profile_alloc:
    from torch.profiler import ProfilerActivity, profile

    body["profiler"] = {}
    for precision in ("fp8", "bf16"):
        with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
            for _ in range(3):
                run(precision)
        events = []
        for event in prof.key_averages():
            if ("empty" in event.key or "fused_experts_cpu" in event.key
                    or "to" == event.key.rsplit("::", 1)[-1]):
                events.append({
                    "key": event.key, "count": event.count,
                    "self_cpu_time_total_us": event.self_cpu_time_total,
                    "cpu_time_total_us": event.cpu_time_total,
                    "self_cpu_memory_usage_bytes": event.self_cpu_memory_usage,
                    "cpu_memory_usage_bytes": event.cpu_memory_usage,
                })
        body["profiler"][precision] = events

    alloc_sizes = {"fp8": 82_313_216, "bf16": 40_370_176}
    body["empty_alloc_free_probe"] = {}
    for precision, nbytes in alloc_sizes.items():
        create_ms, release_ms = [], []
        for _ in range(30):
            t0 = time.perf_counter_ns()
            temporary = torch.empty((nbytes,), dtype=torch.int8)
            t1 = time.perf_counter_ns()
            del temporary
            t2 = time.perf_counter_ns()
            create_ms.append((t1 - t0) / 1e6)
            release_ms.append((t2 - t1) / 1e6)
        body["empty_alloc_free_probe"][precision] = {
            "bytes": nbytes,
            "create_median_ms": median(create_ms),
            "release_median_ms": median(release_ms),
            "create_samples_ms": create_ms,
            "release_samples_ms": release_ms,
        }
Path(args.output).write_text(json.dumps(body, indent=2) + "\n")
print(json.dumps({"median_ms": body["median_ms"], "bf16_over_fp8": body["bf16_over_fp8"],
                  "output_diff": body["output_diff"]}))
