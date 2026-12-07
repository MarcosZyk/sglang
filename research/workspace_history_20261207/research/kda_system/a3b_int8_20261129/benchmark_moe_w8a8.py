"""Matched A3B layer-1 BF16 versus AMX INT8 W8A8 CPU routed-MoE probe.

Uses official BF16 expert/router weights and synthetic activations. Weight quantization
and VNNI packing are preparation steps outside the timed region.
"""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import sys
import time

assert Path("/.dockerenv").exists()
parser = argparse.ArgumentParser()
parser.add_argument("--experts", type=int, default=256)
parser.add_argument("--tokens", type=int, default=1024)
parser.add_argument("--warmups", type=int, default=3)
parser.add_argument("--reps", type=int, default=8)
parser.add_argument("--routing", choices=("balanced", "router"), default="balanced")
parser.add_argument("--capture", default=None)
parser.add_argument("--save-packed", default=None)
parser.add_argument("--output", required=True)
args = parser.parse_args()
assert 8 <= args.experts <= 256 and 1 <= args.tokens <= 4096
assert 1 <= args.warmups <= 10 and 3 <= args.reps <= 30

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
from safetensors import safe_open

torch.set_num_threads(64)
torch.set_num_interop_threads(1)
torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str, cpus)))
M, K, N, E, TOPK = args.tokens, 2304, 1024, args.experts, 8
model = Path("/workspace/models/Kimi-Linear-48B-A3B-Instruct")
shard = model / "model-00001-of-00020.safetensors"
prefix = "model.layers.1.block_sparse_moe"
w13_bf16 = torch.empty((E, 2 * N, K), dtype=torch.bfloat16)
w2_bf16 = torch.empty((E, K, N), dtype=torch.bfloat16)
w13_int8 = torch.empty((E, 2 * N, K), dtype=torch.int8)
w2_int8 = torch.empty((E, K, N), dtype=torch.int8)
s13 = torch.empty((E, 2 * N, 1), dtype=torch.float32)
s2 = torch.empty((E, K, 1), dtype=torch.float32)
start_load = time.perf_counter()

def quantize_rows(source, dest, scales):
    fp32 = source.float()
    scale = fp32.abs().amax(dim=1).clamp_min_(1e-8).div_(127.0)
    dest.copy_(torch.round(fp32 / scale[:, None]).clamp_(-127, 127).to(torch.int8))
    scales[:, 0].copy_(scale)

with safe_open(str(shard), framework="pt", device="cpu") as sf:
    router = sf.get_tensor(prefix + ".gate.weight")[:E].float().contiguous()
    correction = sf.get_tensor(prefix + ".gate.e_score_correction_bias")[:E].float().contiguous()
    for expert in range(E):
        base = f"{prefix}.experts.{expert}"
        w13_bf16[expert, :N].copy_(sf.get_tensor(base + ".w1.weight"))
        w13_bf16[expert, N:].copy_(sf.get_tensor(base + ".w3.weight"))
        w2_bf16[expert].copy_(sf.get_tensor(base + ".w2.weight"))
        quantize_rows(w13_bf16[expert], w13_int8[expert], s13[expert])
        quantize_rows(w2_bf16[expert], w2_int8[expert], s2[expert])

load_quant_s = time.perf_counter() - start_load
start_pack = time.perf_counter()
p13_bf16 = torch.ops.sgl_kernel.convert_weight_packed(w13_bf16)
p2_bf16 = torch.ops.sgl_kernel.convert_weight_packed(w2_bf16)
p13_int8 = torch.ops.sgl_kernel.convert_weight_packed(w13_int8)
p2_int8 = torch.ops.sgl_kernel.convert_weight_packed(w2_int8)
pack_s = time.perf_counter() - start_pack
if args.save_packed:
    destination = Path(args.save_packed)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"w13": p13_int8, "w2": p2_int8, "w13_scale": s13, "w2_scale": s2,
                "source": "official A3B BF16 layer-1 experts, symmetric per-output-channel INT8"}, destination)

if args.capture:
    captured = torch.load(args.capture, map_location="cpu", weights_only=True)
    hidden = captured["hidden"].to(torch.bfloat16).contiguous()
    routes = captured["topk_ids"].to(torch.int32).contiguous()
    router_weights = captured["topk_weights"].to(torch.float32).contiguous()
    assert hidden.shape == (M, K) and routes.shape == (M, TOPK)
    assert router_weights.shape == (M, TOPK)
    assert int(routes.max()) < E and int(routes.min()) >= 0
else:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(20261129)
    hidden = torch.randn((M, K), generator=generator, dtype=torch.float32).to(torch.bfloat16)
    if args.routing == "router":
        scores = torch.sigmoid(hidden.float() @ router.T)
        selected = (scores + correction).topk(TOPK, dim=-1)
        routes = selected.indices.to(torch.int32).contiguous()
        router_weights = scores.gather(1, selected.indices).contiguous()
        router_weights = router_weights / router_weights.sum(dim=-1, keepdim=True)
    else:
        routes = ((torch.arange(M, dtype=torch.int32)[:, None] * TOPK
                  + torch.arange(TOPK, dtype=torch.int32)[None, :]) % E).contiguous()
        router_weights = torch.full((M, TOPK), 1.0 / TOPK, dtype=torch.float32)
counts = torch.bincount(routes.flatten().to(torch.int64), minlength=E)

def run(precision):
    if precision == "bf16":
        return torch.ops.sgl_kernel.fused_experts_cpu(
            hidden, p13_bf16, p2_bf16, router_weights, routes,
            False, 0, None, None, None, None, None,
            None, None, None, None, True, "silu"
        )
    if precision == "int8":
        return torch.ops.sgl_kernel.fused_experts_cpu(
            hidden, p13_int8, p2_int8, router_weights, routes,
            False, 1, s13, s2, None, None, None,
            None, None, None, None, True, "silu"
        )
    raise ValueError(precision)

for _ in range(args.warmups):
    run("bf16")
    run("int8")
reference = run("bf16").float()
candidate = run("int8").float()
diff = (candidate - reference).abs()
reference_abs = reference.abs()
results = {"bf16": [], "int8": [], "bf16_aa": []}
for rep in range(args.reps):
    order = ("bf16", "int8", "bf16_aa") if rep % 2 == 0 else ("bf16_aa", "int8", "bf16")
    for precision in order:
        t0 = time.perf_counter_ns()
        run("bf16" if precision == "bf16_aa" else precision)
        results[precision].append((time.perf_counter_ns() - t0) / 1e6)

med = {key: median(v) for key, v in results.items()}
body = {
    "scope": "official A3B layer-1 expert weights, direct fused_experts_cpu only; captured serving activations/routing if capture supplied, otherwise synthetic",
    "capture_path": args.capture,
    "model_path": str(model),
    "weight_shard": shard.name,
    "configuration": {"M": M, "K": K, "N": N, "E": E, "topk": TOPK, "cores": 64,
                      "warmups": args.warmups, "reps": args.reps,
                      "weight_quant": "signed INT8 symmetric per output channel, max-abs/127",
                      "activation_quant": "kernel dynamic INT8 per token", "is_vnni": True,
                      "routing": "captured" if args.capture else args.routing},
    "preparation_s": {"load_and_quantize": load_quant_s, "pack": pack_s},
    "weight_storage_bytes": {
        "bf16": w13_bf16.numel() * w13_bf16.element_size() + w2_bf16.numel() * w2_bf16.element_size(),
        "int8": w13_int8.numel() * w13_int8.element_size() + w2_int8.numel() * w2_int8.element_size()
    },
    "routing": {"active_experts": int((counts > 0).sum()), "min_tokens_per_expert": int(counts.min()),
                "median_tokens_per_expert": float(counts.float().median()), "max_tokens_per_expert": int(counts.max())},
    "output_error": {
        "max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
        "rms_relative": float(torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(reference)),
        "reference_abs_mean": float(reference_abs.mean()),
        "candidate_finite": bool(torch.isfinite(candidate).all())
    },
    "samples_ms": results,
    "median_ms": med,
    "speedup_bf16_over_int8": med["bf16"] / med["int8"],
    "bf16_aa_ratio": med["bf16"] / med["bf16_aa"]
}
Path(args.output).parent.mkdir(parents=True, exist_ok=True)
Path(args.output).write_text(json.dumps(body, indent=2) + "\n")
print(json.dumps({"median_ms": med, "speedup": body["speedup_bf16_over_int8"],
                  "error": body["output_error"], "routing": body["routing"]}))
