"""Isolated byte and ownership validation of the actual A3B gate branch; Docker only."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import sys
import torch

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
SRC = ROOT / "research/kda_system/short_conv_support_20261127/graph_joint_20261127"
sys.path.insert(0, str(ROOT / "research/kda_system/gpu_naive_port_v5_20261111"))
os.environ.setdefault("AMX_DIAG_CONTROL", "/tmp/kda_joint_validation_control.json")
os.environ.setdefault("AMX_DIAG_PROFILE", "/tmp/kda_joint_validation_profile.jsonl")
os.environ.setdefault("AMX_REVALIDATION_GEOMETRY", "/tmp/kda_joint_validation_geometry.jsonl")
import sglang_runtime_v2 as shared
import graph_joint_serving_runtime_v1 as joint
joint.ORIGINAL_PREPARE = shared.prepare

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.manual_seed(20261127)

def same_bits(x, y):
    return (x.dtype == y.dtype and x.shape == y.shape and
            torch.equal(x.contiguous().view(torch.uint8),
                        y.contiguous().view(torch.uint8)))

def check(name, g, beta, A, bias, bound):
    T = g.numel() // (32*128)
    input_before = g.contiguous().view(torch.uint8).clone()
    params = dict(A_log=A, dt_bias=bias, lower_bound=bound, beta_is_raw=True)
    ref_gate, ref_beta = shared.prepare(g, beta, T, 32, **params)
    gate, b = joint.owned_prepare(g, beta, T, 32, **params)
    assert same_bits(ref_gate, gate), name
    assert same_bits(ref_beta, b), name + " beta"
    assert torch.equal(input_before, g.contiguous().view(torch.uint8)), name + " caller input"
    assert gate.untyped_storage().data_ptr() != g.untyped_storage().data_ptr()
    gate2, _ = joint.owned_prepare(g, beta, T, 32, **params)
    assert gate2.untyped_storage().data_ptr() != gate.untyped_storage().data_ptr()
    return dict(name=name, dtype=str(g.dtype), shape=list(g.shape),
                stride=list(g.stride()), bound=bound, elements=gate.numel(),
                gate_bitwise=True, beta_bitwise=True,
                input_unchanged=True, output_owned=True)

H, D = 32, 128
A = torch.linspace(-3, 3, H)
bias = torch.randn(H, D)
rows = []
with torch.inference_mode():
    for T in (1, 4, 37, 1048):
        g = torch.randn((1,T,H,D), dtype=torch.bfloat16)
        beta = torch.randn((1,T,H), dtype=torch.bfloat16)
        rows.append(check(f"contiguous_T{T}", g, beta, A, bias, None))
        rows.append(check(f"bounded_T{T}", g, beta, A, bias, -5.0))
    T = 37
    g = torch.randn((T+2,H,D+3), dtype=torch.float32)[1:T+1,:,:D]
    beta = torch.randn((1,T,H), dtype=torch.bfloat16)
    rows.append(check("offset_fp32_T37", g, beta, A, bias, None))
    patterns = torch.arange(65536, dtype=torch.int32).to(torch.uint16)
    g = patterns.view(torch.bfloat16).reshape(1,16,H,D)
    beta = torch.randn((1,16,H), dtype=torch.bfloat16)
    for bound in (None, -5.0):
        rows.append(check(f"all_BF16_patterns_{bound}", g, beta, A, bias, bound))
out = ROOT / "reports/kda_system/short_conv_support_20261127/graph_joint_20261127/owned_gate_validation_formal_v1.json"
out.parent.mkdir(parents=True, exist_ok=True)
receipt = dict(complete=True, passed=True, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               torch_version=torch.__version__, cases=rows,
               exhaustive_bf16_patterns=65536,
               source_sha256={name:hashlib.sha256((SRC/name).read_bytes()).hexdigest()
                              for name in ("validate_formal_gate_v1.py", "graph_joint_serving_runtime_v1.py")})
out.write_text(json.dumps(receipt, indent=2) + "\n")
print("OWNED_GATE_VALIDATION", json.dumps(dict(cases=len(rows), elements=sum(x["elements"] for x in rows),
                                              passed=True, receipt=str(out))), flush=True)
