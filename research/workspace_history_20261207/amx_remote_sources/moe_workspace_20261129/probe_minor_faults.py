"""Diagnostic minor-fault probe for allocated vs reused BF16 MoE scratch."""
import datetime
import json
import os
from pathlib import Path
import resource
import sys
import time

assert Path("/.dockerenv").exists()
sys.path.insert(0, "/workspace/research/kda_system")
from balanced_affinity import configure, verify

cpus = configure(64)
import torch
import sgl_kernel
from runtime import required_capacity
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
affinity = verify(64, cpus)
os.sched_setaffinity(0, cpus)
torch.manual_seed(20261129)
torch.ops.load_library(
    "/workspace/.cache/moe_workspace_breakdown_20261129/build/sgl_moe_workspace_breakdown_20261129.so"
)
M, K, N, E, TOPK = 1024, 2304, 1024, 8, 8
x = torch.randn(M, K, dtype=torch.bfloat16)
w1 = torch.ops.sgl_kernel.convert_weight_packed(
    torch.randn(E, 2 * N, K, dtype=torch.bfloat16)
)
w2 = torch.ops.sgl_kernel.convert_weight_packed(
    torch.randn(E, K, N, dtype=torch.bfloat16)
)
topk_ids = torch.randint(E, (M, TOPK), dtype=torch.int32)
topk_weights = torch.rand(M, TOPK, dtype=torch.float32)
topk_weights /= topk_weights.sum(-1, keepdim=True)
ids_size, data_size = required_capacity(M, K, N, E, TOPK, 64)
ids_workspace = torch.empty(ids_size, dtype=torch.int32)
data_workspace = torch.empty(data_size, dtype=torch.int8)
ids_workspace.zero_()
data_workspace.zero_()
args = (
    x, w1, w2, topk_weights, topk_ids, False, 0,
    None, None, None, None, None, None, None, None, None, True, "silu"
)
phase_names = (
    "setup_and_init", "sort_and_align", "workspace_prepare",
    "gemm1_and_activation", "gemm2_and_route_weight", "topk_reduce",
    "dispatch_other", "operator_total", "cpp_wrapper_total"
)
rows = []
reference = None
for rep in range(5):
    for variant in ("A1", "B", "A2"):
        reuse = variant == "B"
        before = resource.getrusage(resource.RUSAGE_SELF)
        start = time.perf_counter_ns()
        output, times = torch.ops.sgl_moe_workspace_breakdown.fused_experts_cpu(
            *args, ids_workspace, data_workspace, reuse
        )
        wall_ms = (time.perf_counter_ns() - start) / 1e6
        after = resource.getrusage(resource.RUSAGE_SELF)
        if variant == "A1":
            reference = output
        else:
            assert torch.equal(reference, output)
        rows.append(dict(
            rep=rep, variant=variant,
            minor_faults=after.ru_minflt - before.ru_minflt,
            major_faults=after.ru_majflt - before.ru_majflt,
            wall_ms=wall_ms,
            phases_ms=dict(zip(phase_names, times.tolist())),
            output_equal_to_a1=bool(torch.equal(reference, output)),
        ))
        print("MOE_FAULT_PROBE", rep, variant, rows[-1]["minor_faults"],
              round(wall_ms, 3), flush=True)
out = dict(
    created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    geometry=dict(m=M, k=K, n=N, e=E, topk=TOPK, threads=64),
    workspace_bytes=dict(ids=ids_size * 4, data=data_size),
    affinity=affinity, rows=rows,
)
dest = Path("/workspace/reports/kda_system/moe_workspace_20261129") / (
    "minor_fault_probe_" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".json"
)
dest.write_text(json.dumps(out, indent=2) + "\n")
print("MOE_FAULT_PROBE_COMPLETE", dest, flush=True)
