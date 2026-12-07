"""Audit A3B f/g stage-B alternatives after the actual packed AMX stage-A call.

Each timed stage-B invocation follows stage A on a fresh hidden-state projection.
This is a synthetic exact-shape/stride comparison, not a serving latency result.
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
gc.disable()
import sgl_kernel

torch.manual_seed(20261127)
rows = []
with torch.inference_mode():
    stage_a_weight = torch.randn((12576, 2304), dtype=torch.bfloat16).mul_(0.02)
    stage_b_weight = torch.randn((2, 4096, 128), dtype=torch.bfloat16).mul_(0.02)
    stage_a_packed = torch.ops.sgl_kernel.convert_weight_packed(stage_a_weight)
    stage_b_packed = tuple(
        torch.ops.sgl_kernel.convert_weight_packed(stage_b_weight[i].contiguous())
        for i in range(2)
    )
    stage_b_weight_t = stage_b_weight.transpose(-1, -2)

    def project_a(hidden):
        return torch.ops.sgl_kernel.weight_packed_linear(
            hidden, stage_a_packed, None, True
        )

    def stage_b_input(stage_a_output, tokens):
        x = stage_a_output[:, 12320:12576].view(tokens, 2, 128).transpose(0, 1)
        assert x.shape == (2, tokens, 128)
        assert x.stride() == (128, 12576, 1)
        return x

    def bmm(x):
        return torch.bmm(x, stage_b_weight_t).unbind(0)

    def mm_tuple(x):
        return tuple(
            torch.mm(x[i], stage_b_weight_t[i]) for i in range(2)
        )

    def packed_tuple(x):
        return tuple(
            torch.ops.sgl_kernel.weight_packed_linear(
                x[i].contiguous(), stage_b_packed[i], None, True
            )
            for i in range(2)
        )

    methods = {"bmm": bmm, "mm_tuple": mm_tuple, "packed_tuple": packed_tuple}
    names = tuple(methods)
    for tokens in (4096, 1048, 4):
        hidden = torch.randn((tokens, 2304), dtype=torch.bfloat16)
        fused = project_a(hidden)
        x = stage_b_input(fused, tokens)
        expected = bmm(x)
        errors = {}
        for name in ("mm_tuple", "packed_tuple"):
            candidate = methods[name](x)
            assert len(candidate) == len(expected) == 2
            differences = [
                (candidate[i].float() - expected[i].float()).abs()
                for i in range(2)
            ]
            errors[name] = dict(
                max_abs=max(float(z.max()) for z in differences),
                nrms=(
                    sum(float(z.square().sum()) for z in differences)
                    / sum(y.numel() for y in expected)
                ) ** 0.5
                / max(
                    (
                        sum(float(y.float().square().sum()) for y in expected)
                        / sum(y.numel() for y in expected)
                    ) ** 0.5,
                    1e-30,
                ),
            )
        del x, fused, expected
        for _ in range(5):
            for name in names:
                fused = project_a(hidden)
                x = stage_b_input(fused, tokens)
                out = methods[name](x)
                del out, x, fused
        samples = {name: [] for name in names}
        for trial in range(24):
            order = names[trial % 3:] + names[:trial % 3]
            for name in order:
                fused = project_a(hidden)
                x = stage_b_input(fused, tokens)
                start = time.perf_counter_ns()
                output = methods[name](x)
                samples[name].append((time.perf_counter_ns() - start) / 1e6)
                del output, x, fused
        medians = {name: statistics.median(values) for name, values in samples.items()}
        rows.append(dict(
            tokens=tokens,
            hidden_shape=list(hidden.shape),
            stage_a_output_shape=[tokens, 12576],
            stage_b_input_shape=[2, tokens, 128],
            stage_b_input_stride=[128, 12576, 1],
            stage_b_weight_shape=list(stage_b_weight.shape),
            output_shapes=[[tokens, 4096], [tokens, 4096]],
            dtype="torch.bfloat16",
            median_ms=medians,
            by_order_position_median_ms={
                name: [statistics.median(values[p::3]) for p in range(3)]
                for name, values in samples.items()
            },
            alternative_over_bmm={
                name: medians[name] / medians["bmm"]
                for name in ("mm_tuple", "packed_tuple")
            },
            numerical_error=errors,
            samples=samples,
        ))
        print("BMM_AUDIT_V4", tokens, medians, flush=True)

receipt = dict(
    complete=True,
    utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    method="Synthetic BF16 exact-shape/stride stage B timed after real packed AMX stage A; stage A and weight packing excluded from timed window.",
    docker=True,
    workers=64,
    torch_version=torch.__version__,
    affinity=affinity,
    rows=rows,
)
out = ROOT / "reports/kda_system/short_conv_support_20261127/projection_bmm_audit_v4.json"
out.write_text(json.dumps(receipt, indent=2) + "\n")
print("BMM_AUDIT_V4_COMPLETE", out, flush=True)
