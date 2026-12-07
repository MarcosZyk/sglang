"""Paired isolated post-convolution SiLU/cast pilot; Docker only."""
from pathlib import Path
import datetime
import hashlib
import json
import math
import os
import statistics
import sys
import time

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
sys.path.insert(0, str(ROOT / "research/kda_system"))
from balanced_affinity import configure, verify
cpus = configure(64)
import torch
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
affinity = verify(64, cpus)
os.sched_setaffinity(0, cpus)
receipt = json.loads((ROOT / ".cache/torch_extensions/kda_silu_cast_20261127/receipt.json").read_text())
assert receipt["complete"]
assert hashlib.sha256((ROOT / receipt["source"]).read_bytes()).hexdigest() == receipt["source_sha256"]
assert hashlib.sha256((ROOT / receipt["binary"]).read_bytes()).hexdigest() == receipt["binary_sha256"]
torch.ops.load_library(str(ROOT / receipt["binary"]))
torch.manual_seed(20261127)
rows = []
with torch.inference_mode():
    for tokens in (4096, 1048, 4):
        raw = torch.randn((tokens, 12288), dtype=torch.float32) * 0.5
        methods = {
            "torch_silu_then_cast": lambda x: torch.nn.functional.silu(x, inplace=True).to(torch.bfloat16),
            "fused_silu_cast": lambda x: torch.ops.kda_silu_cast_20261127.run(x, 32768),
        }
        for _ in range(4):
            for fn in methods.values():
                x = raw.clone()
                y = fn(x)
                del x, y
        samples = {name: [] for name in methods}
        names = list(methods)
        for trial in range(20):
            order = names if trial % 2 == 0 else names[::-1]
            for name in order:
                x = raw.clone()
                start = time.perf_counter_ns()
                y = methods[name](x)
                samples[name].append((time.perf_counter_ns() - start) / 1e6)
                del x, y
        med = {name: statistics.median(v) for name,v in samples.items()}
        rows.append(dict(
            tokens=tokens,
            shape=[tokens,12288],
            fp32_mib=tokens*12288*4/2**20,
            bf16_mib=tokens*12288*2/2**20,
            median_ms=med,
            speedup=med["torch_silu_then_cast"]/med["fused_silu_cast"],
            sample_ms=samples,
        ))
        print("SILU_CAST_BENCH",tokens,med,flush=True)
out = ROOT / "reports/kda_system/short_conv_support_20261127/graph_joint_20261127/silu_cast_bench.json"
out.parent.mkdir(parents=True,exist_ok=True)
result=dict(
    complete=True,
    utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    source_sha256=receipt["source_sha256"],
    binary_sha256=receipt["binary_sha256"],
    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    method="Paired isolated post-convolution stage on synthetic FP32 raw output; per-trial clone outside timer.",
    workers=64,
    affinity=affinity,
    rows=rows,
)
out.write_text(json.dumps(result,indent=2)+"\n")
print("BENCH_RECEIPT",out,flush=True)
