"""Check whether the fused SiLU->BF16 pilot matches PyTorch exactly."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import sys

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
source = ROOT / receipt["source"]
binary = ROOT / receipt["binary"]
assert receipt["complete"]
assert hashlib.sha256(source.read_bytes()).hexdigest() == receipt["source_sha256"]
assert hashlib.sha256(binary.read_bytes()).hexdigest() == receipt["binary_sha256"]
torch.ops.load_library(str(binary))
torch.manual_seed(20261127)
rows = []
with torch.inference_mode():
    for n in (1, 7, 16, 31, 1024, 100000):
        x = torch.randn(n, dtype=torch.float32) * 8
        reference = torch.nn.functional.silu(x.clone(), inplace=True).to(torch.bfloat16)
        candidate = torch.ops.kda_silu_cast_20261127.run(x, 16384)
        mismatch = int((reference.view(torch.uint16) != candidate.view(torch.uint16)).sum())
        diff = (reference.float() - candidate.float()).abs()
        rows.append(dict(n=n, mismatch=mismatch, max_abs=float(diff.max())))
    bits = torch.arange(65536, dtype=torch.int32).to(torch.uint16)
    values = bits.view(torch.bfloat16).float()
    finite = values[values.isfinite()].contiguous()
    reference = torch.nn.functional.silu(finite.clone(), inplace=True).to(torch.bfloat16)
    candidate = torch.ops.kda_silu_cast_20261127.run(finite, 16384)
    mismatch = int((reference.view(torch.uint16) != candidate.view(torch.uint16)).sum())
    diff = (reference.float() - candidate.float()).abs()
    rows.append(dict(n=int(finite.numel()), source="all_finite_BF16_patterns", mismatch=mismatch, max_abs=float(diff.max())))
    shape = (4096, 12288)
    x = torch.randn(shape, dtype=torch.float32) * 0.5
    reference = torch.nn.functional.silu(x.clone(), inplace=True).to(torch.bfloat16)
    candidate = torch.ops.kda_silu_cast_20261127.run(x, 32768)
    mismatch = int((reference.view(torch.uint16) != candidate.view(torch.uint16)).sum())
    diff = (reference.float() - candidate.float()).abs()
    rows.append(dict(shape=list(shape), mismatch=mismatch, max_abs=float(diff.max()),
                     nrms=float(diff.square().mean().sqrt()) /
                     max(float(reference.float().square().mean().sqrt()), 1e-30)))
out = ROOT / "reports/kda_system/short_conv_support_20261127/graph_joint_20261127/silu_cast_validation.json"
out.parent.mkdir(parents=True, exist_ok=True)
result = dict(
    complete=True,
    utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    source_sha256=receipt["source_sha256"],
    binary_sha256=receipt["binary_sha256"],
    torch_version=torch.__version__,
    workers=64,
    affinity=affinity,
    rows=rows,
)
out.write_text(json.dumps(result, indent=2) + "\n")
print("SILU_CAST_VALIDATION",json.dumps(rows),flush=True)
print("RECEIPT",out,flush=True)
