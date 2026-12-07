"""Compare the exact A3B forget/gate batched projection geometry on AMX CPU.

Synthetic BF16 operands use the serving shapes and weights. Weight packing is
done before timing, as during model loading. This does not replace a trained
model correctness check if the alternative is adopted.
"""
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

assert hasattr(torch.ops.sgl_kernel, "convert_weight_packed")
assert hasattr(torch.ops.sgl_kernel, "weight_packed_linear")
torch.manual_seed(20261127)
GC_ENABLED = gc.isenabled()
gc.disable()
rows = []
with torch.inference_mode():
    weight = torch.randn((2, 4096, 128), dtype=torch.bfloat16)
    packed = [
        torch.ops.sgl_kernel.convert_weight_packed(weight[i].contiguous())
        for i in range(2)
    ]
    for tokens in (4096, 1048, 4):
        x = torch.randn((2, tokens, 128), dtype=torch.bfloat16)
        def bmm():
            return torch.bmm(x, weight.transpose(-1, -2))
        def packed_pair():
            return torch.stack([
                torch.ops.sgl_kernel.weight_packed_linear(
                    x[i].contiguous(), packed[i], None, True
                )
                for i in range(2)
            ], dim=0)
        expected = bmm()
        candidate = packed_pair()
        assert expected.shape == candidate.shape == (2, tokens, 4096)
        assert expected.dtype == candidate.dtype == torch.bfloat16
        diff = (expected.float() - candidate.float()).abs()
        ref_rms = float(expected.float().square().mean().sqrt())
        max_abs = float(diff.max())
        rms_diff = float(diff.square().mean().sqrt())
        for _ in range(5):
            bmm()
            packed_pair()
        times = {"bmm": [], "packed_pair": []}
        funcs = {"bmm": bmm, "packed_pair": packed_pair}
        for trial in range(16):
            order = ("bmm", "packed_pair") if trial % 2 == 0 else ("packed_pair", "bmm")
            for name in order:
                start = time.perf_counter_ns()
                out = funcs[name]()
                times[name].append((time.perf_counter_ns() - start) / 1e6)
                del out
        row = dict(
            tokens=tokens,
            input_shape=list(x.shape),
            weight_shape=list(weight.shape),
            dtype=str(x.dtype),
            output_shape=list(expected.shape),
            max_abs_difference=max_abs,
            rms_difference=rms_diff,
            normalized_rms_difference=rms_diff / max(ref_rms, 1e-30),
            bmm_ms_median=statistics.median(times["bmm"]),
            packed_pair_ms_median=statistics.median(times["packed_pair"]),
            bmm_ms_range=[min(times["bmm"]), max(times["bmm"])],
            packed_pair_ms_range=[min(times["packed_pair"]), max(times["packed_pair"])],
            bmm_over_packed_pair=(
                statistics.median(times["bmm"])
                / statistics.median(times["packed_pair"])
            ),
            samples=times,
        )
        rows.append(row)
        print("PROJECTION_BMM_AUDIT", tokens, row["bmm_ms_median"],
              row["packed_pair_ms_median"], row["bmm_over_packed_pair"], flush=True)
if GC_ENABLED:
    gc.enable()
receipt = dict(
    complete=True,
    utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    method="Synthetic exact-shape BF16 CPU operator comparison; no trained-model substitution",
    docker=True,
    torch_version=torch.__version__,
    workers=64,
    affinity=affinity,
    weight_pack_excluded_from_timing=True,
    rows=rows,
)
out = ROOT / "reports/kda_system/short_conv_support_20261127/projection_bmm_audit_v1.json"
out.write_text(json.dumps(receipt, indent=2) + "\n")
print("PROJECTION_BMM_AUDIT_COMPLETE", out, flush=True)
