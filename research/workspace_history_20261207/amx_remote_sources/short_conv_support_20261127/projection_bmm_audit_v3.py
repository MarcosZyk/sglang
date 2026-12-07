"""Compare BF16 batched projection using the real A3B fused-output stride."""
from pathlib import Path
import datetime
import gc
import hashlib
import json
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
import sgl_kernel

torch.manual_seed(20261127)
gc.disable()
rows = []
with torch.inference_mode():
    weight = torch.randn((2, 4096, 128), dtype=torch.bfloat16)
    packed = [
        torch.ops.sgl_kernel.convert_weight_packed(weight[i].contiguous())
        for i in range(2)
    ]
    for tokens in (4096, 1048, 4):
        fused = torch.randn((tokens, 12576), dtype=torch.bfloat16)
        x = fused[:, 12320:12576].view(tokens, 2, 128).transpose(0, 1)
        assert x.shape == (2, tokens, 128)
        assert x.stride() == (128, 12576, 1)
        def bmm():
            return torch.bmm(x, weight.transpose(-1, -2))
        def mm_pair():
            return torch.stack([
                torch.mm(x[i], weight[i].transpose(0, 1))
                for i in range(2)
            ], dim=0)
        def packed_pair():
            return torch.stack([
                torch.ops.sgl_kernel.weight_packed_linear(
                    x[i].contiguous(), packed[i], None, True
                )
                for i in range(2)
            ], dim=0)
        methods = {
            "bmm": bmm,
            "mm_pair": mm_pair,
            "packed_pair": packed_pair,
        }
        expected = bmm()
        error = {}
        for name in ("mm_pair", "packed_pair"):
            candidate = methods[name]()
            assert candidate.shape == expected.shape
            assert candidate.dtype == expected.dtype == torch.bfloat16
            difference = (candidate.float() - expected.float()).abs()
            error[name] = dict(
                max_abs=float(difference.max()),
                nrms=float(difference.square().mean().sqrt())
                / max(float(expected.float().square().mean().sqrt()), 1e-30),
            )
        for _ in range(6):
            for fn in methods.values():
                fn()
        times = {name: [] for name in methods}
        names = tuple(methods)
        for trial in range(24):
            order = names[trial % 3:] + names[:trial % 3]
            for name in order:
                start = time.perf_counter_ns()
                output = methods[name]()
                times[name].append((time.perf_counter_ns() - start) / 1e6)
                del output
        medians = {name: statistics.median(values) for name, values in times.items()}
        row = dict(
            tokens=tokens,
            input_shape=list(x.shape),
            input_stride=list(x.stride()),
            weight_shape=list(weight.shape),
            output_shape=list(expected.shape),
            dtype=str(expected.dtype),
            median_ms=medians,
            range_ms={name: [min(values), max(values)] for name, values in times.items()},
            alternative_over_bmm={
                name: medians[name] / medians["bmm"]
                for name in ("mm_pair", "packed_pair")
            },
            numerical_error=error,
            samples=times,
        )
        rows.append(row)
        print("BMM_AUDIT_V3", tokens, medians, flush=True)
receipt = dict(
    complete=True,
    utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    method="Synthetic exact-shape and exact-stride BF16 CPU comparison; weight packing excluded",
    docker=True,
    workers=64,
    torch_version=torch.__version__,
    affinity=affinity,
    rows=rows,
)
out = ROOT / "reports/kda_system/short_conv_support_20261127/projection_bmm_audit_v3.json"
out.write_text(json.dumps(receipt, indent=2) + "\n")
print("BMM_AUDIT_V3_COMPLETE", out, flush=True)
