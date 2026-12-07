"""Prefill-only gated RMSNorm diagnosis on real A3B and K3 layer tensors.
Run inside amx-a3b-bench. This does not change the deployed operator.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import random
import resource
import statistics
import sys
import time

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
SYS = ROOT / "research/kda_system"
sys.path.insert(0, str(SYS))
from balanced_affinity import configure, verify

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["a3b", "k3"], required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
cores = 64
cpus = configure(cores)
import torch
import torch.nn.functional as F
torch.set_grad_enabled(False)
torch.set_num_threads(cores)
torch.set_num_interop_threads(1)
affinity = verify(cores, cpus)
assert not os.environ.get("LD_PRELOAD")
out_path = Path(args.out)
out_path.parent.mkdir(parents=True, exist_ok=True)
assert not out_path.exists(), out_path
source = Path(__file__)
unified = SYS / "short_conv_support_20261127/unified_operator_20261128/kda_unified_v2.cpp"
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def elapsed(t):
    return (time.perf_counter_ns() - t) / 1e6
def ms_median(rows, field):
    return statistics.median(row[field] for row in rows)
record = dict(
    complete=False, started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    model=args.model, cores=cores, affinity=affinity, torch_version=torch.__version__,
    source_sha256=sha(source), unified_source_sha256=sha(unified),
    image_digest="sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503",
    scope="Prefill-only diagnosis. Current unified-v2 ATen norm expression is reproduced on real layer operands; standalone norm controls are not integrated operator speedups.",
)
def save():
    out_path.write_text(json.dumps(record, indent=2) + "\n")
save()
if args.model == "a3b":
    capture = ROOT / "reports/kda_system/bridge_diagnosis_20261109/capture/norm.pt"
    obj = torch.load(capture, map_location="cpu", weights_only=True)
    x, g, weight, bias, eps = obj["x"], obj["g"], obj["weight"], obj["bias"], obj["eps"]
    record["input"] = dict(
        provenance="Actual A3B KDA layer norm input captured during SGLang 2048-token prefill, Nov 9; separate fresh full-layer profile is in a3b_prefill_layer.",
        capture=str(capture.relative_to(ROOT)), capture_sha256=sha(capture),
        layer="captured KDA layer (capture did not record layer id)",
    )
else:
    from complete_layer_impl import DenseLayer, weights, error, H, D, EPS
    oracle = ROOT / ".cache/kda_trained/layer_oracles/large_observation.pt"
    data = torch.load(oracle, map_location="cpu", weights_only=True)
    assert int(data["cu"][-1]) == 1024 and data["cu"].numel() == 2
    binary = ROOT / ".cache/torch_extensions/kda_system/kda_system.so"
    torch.ops.load_library(str(binary))
    layer = DenseLayer(weights())
    w = layer.w
    def split_finish(hidden, core, gate):
        t0 = time.perf_counter_ns()
        z = core.float() * torch.rsqrt(core.float().square().mean(-1, keepdim=True) + EPS)
        z = (z * w["self_attn.o_norm.weight"].float() * gate.float().sigmoid()).to(torch.bfloat16)
        t1 = time.perf_counter_ns()
        attn = F.linear(z.reshape(-1, H * D), w["self_attn.o_proj.weight"])
        t2 = time.perf_counter_ns()
        v = torch.stack([hidden, attn], dim=1).float()
        k = v * torch.rsqrt(v.square().mean(-1, keepdim=True) + EPS)
        scores = (k * (w["mlp_res_norm.weight"].float() * w["mlp_res_proj.weight"].squeeze(0).float())).sum(-1)
        mixed = torch.matmul(scores.softmax(-1).unsqueeze(1), v).squeeze(1).to(hidden.dtype)
        xx = layer.norm(mixed, "post_attention_layernorm")
        gu = torch.cat([F.linear(xx, w["mlp.gate_proj.weight"]), F.linear(xx, w["mlp.up_proj.weight"])], dim=-1)
        a, b = gu.chunk(2, dim=-1)
        a, b = a.float(), b.float()
        from complete_layer_impl import CONFIG
        situ_beta = CONFIG["activation_situ_beta"]
        linear_beta = CONFIG["activation_situ_linear_beta"]
        a = situ_beta * torch.tanh(a / situ_beta) * a.sigmoid()
        b = linear_beta * torch.tanh(b / linear_beta)
        mlp = F.linear((a * b).to(xx.dtype), w["mlp.down_proj.weight"])
        t3 = time.perf_counter_ns()
        return attn + mlp, hidden.unsqueeze(1), {
            "gated_norm_ms": (t1 - t0) / 1e6,
            "output_projection_ms": (t2 - t1) / 1e6,
            "residual_mlp_ms": (t3 - t2) / 1e6,
        }
    def layer_pass():
        pool = torch.zeros(2, H, D, D)
        pool[:1].copy_(data["initial_state"])
        t0 = time.perf_counter_ns()
        (q, k, v, decay, beta, gate), conv = layer.prepare(data["hidden"], data["cu"], data["initial_conv"])
        t1 = time.perf_counter_ns()
        core, _ = torch.ops.kda_system.forward(q, k, v, decay, beta, pool, data["indices"], data["cu"], 32, 7)
        t2 = time.perf_counter_ns()
        output, block, finish_times = split_finish(data["hidden"], core, gate)
        t3 = time.perf_counter_ns()
        times = dict(prepare_ms=(t1-t0)/1e6, recurrence_ms=(t2-t1)/1e6,
                     finish_ms=(t3-t2)/1e6, layer_ms=(t3-t0)/1e6, **finish_times)
        return core, gate, output, block, pool[:1], times
    for _ in range(2):
        layer_pass()
    layer_rows = []
    for _ in range(5):
        core, gate, layer_output, block, state, times = layer_pass()
        layer_rows.append(times)
    record["k3_layer"] = dict(
        windows=layer_rows,
        medians_ms={key: ms_median(layer_rows, key) for key in layer_rows[0]},
        output_error=error(layer_output, data["output"]),
        state_error=error(state, data["state"]),
        block_bitwise=bool(torch.equal(block, data["block"])),
    )
    assert record["k3_layer"]["output_error"]["normalized_rms"] < .02
    x, g, weight, bias, eps = core.reshape(1, 1024, H, D), gate, w["self_attn.o_norm.weight"], None, EPS
    record["input"] = dict(
        provenance="Kimi-K3 trained dense decoder layer0; image-derived large_observation oracle 1024-token prefill; prepare and CPU KDA recurrence produce current norm operands.",
        oracle=str(oracle.relative_to(ROOT)), oracle_sha256=sha(oracle),
        model_revision="f831ab66814297da540d832a5235f8e904f29d06",
        core_binary_sha256=sha(binary), layer=0,
    )
record["shape"] = dict(x=list(x.shape), x_stride=list(x.stride()),
                       gate=list(g.shape), gate_stride=list(g.stride()),
                       weight=list(weight.shape) if weight is not None else None,
                       x_dtype=str(x.dtype), gate_dtype=str(g.dtype),
                       bias=bias is not None, eps=eps)
assert x.dtype == g.dtype == torch.bfloat16
assert x.shape[-1] == 128 and x.numel() == g.numel()
assert bias is None

def exact():
    xf = x.to(torch.float32)
    xf2 = x.to(torch.float32)
    sq = xf2 * xf2
    mean = sq.mean(-1, True)
    inv = (mean + eps).rsqrt()
    normalized = xf * inv
    if weight is not None:
        normalized = normalized * weight.to(torch.float32)
    if bias is not None:
        normalized = normalized + bias.to(torch.float32)
    gf = g.reshape(x.shape).to(torch.float32)
    return (normalized * gf.sigmoid()).to(x.dtype)

def one_x():
    xf = x.to(torch.float32)
    sq = xf * xf
    mean = sq.mean(-1, True)
    inv = (mean + eps).rsqrt()
    normalized = xf * inv
    if weight is not None:
        normalized = normalized * weight.to(torch.float32)
    if bias is not None:
        normalized = normalized + bias.to(torch.float32)
    gf = g.reshape(x.shape).to(torch.float32)
    return (normalized * gf.sigmoid()).to(x.dtype)

small = list(x.shape)
small[-1] = 1
scratch = {key: torch.empty_like(x, dtype=torch.float32) for key in
           ("xf", "xf2", "sq", "normalized", "weighted", "gf", "sig", "product")}
scratch.update({key: torch.empty(small, dtype=torch.float32) for key in ("mean", "eps", "inv")})
for item in scratch.values():
    item.zero_()
def resident():
    b = scratch
    b["xf"].copy_(x)
    b["xf2"].copy_(x)
    torch.mul(b["xf2"], b["xf2"], out=b["sq"])
    torch.mean(b["sq"], dim=-1, keepdim=True, out=b["mean"])
    torch.add(b["mean"], eps, out=b["eps"])
    torch.rsqrt(b["eps"], out=b["inv"])
    torch.mul(b["xf"], b["inv"], out=b["normalized"])
    if weight is not None:
        torch.mul(b["normalized"], weight.to(torch.float32), out=b["weighted"])
        value = b["weighted"]
    else:
        value = b["normalized"]
    b["gf"].copy_(g.reshape(x.shape))
    torch.sigmoid(b["gf"], out=b["sig"])
    torch.mul(value, b["sig"], out=b["product"])
    return b["product"].to(x.dtype)

ref = exact()
checks = {}
for name, fn in (("one_x", one_x), ("resident", resident)):
    got = fn()
    checks[name] = dict(bitwise=bool(torch.equal(ref, got)),
                        max_abs=float((ref.float()-got.float()).abs().max()))
    assert checks[name]["bitwise"], checks
record["checks"] = checks
record["scratch_bytes"] = sum(t.numel()*t.element_size() for t in scratch.values())
record["bf16_output_bytes"] = ref.numel()*ref.element_size()
del ref
functions = {"exact_A": exact, "exact_B": exact, "one_x": one_x, "resident": resident}
for _ in range(2):
    for fn in functions.values():
        value = fn()
        del value
rng = random.Random(20261128)
windows = []
for rep in range(11):
    order = list(functions)
    rng.shuffle(order)
    row = {"rep":rep, "order":order, "variants":{}}
    for name in order:
        fn = functions[name]
        before = resource.getrusage(resource.RUSAGE_SELF)
        t0 = time.perf_counter_ns()
        value = fn()
        wall = elapsed(t0)
        after = resource.getrusage(resource.RUSAGE_SELF)
        row["variants"][name] = dict(
            wall_ms=wall, minor_faults=after.ru_minflt-before.ru_minflt,
            major_faults=after.ru_majflt-before.ru_majflt,
            user_cpu_ms=(after.ru_utime-before.ru_utime)*1000,
            system_cpu_ms=(after.ru_stime-before.ru_stime)*1000,
        )
        del value
    windows.append(row)
record["norm_windows"] = windows
record["norm_medians"] = {name: {key: statistics.median(w["variants"][name][key] for w in windows)
                                 for key in windows[0]["variants"][name]}
                          for name in functions}
save()

def timed(name, fn, details):
    before = resource.getrusage(resource.RUSAGE_SELF)
    t0 = time.perf_counter_ns()
    value = fn()
    wall = elapsed(t0)
    after = resource.getrusage(resource.RUSAGE_SELF)
    details.append(dict(name=name, wall_ms=wall,
                        minor_faults=after.ru_minflt-before.ru_minflt,
                        system_cpu_ms=(after.ru_stime-before.ru_stime)*1000))
    return value

def exact_steps():
    details = []
    xf = timed("x_to_fp32_first", lambda:x.to(torch.float32), details)
    xf2 = timed("x_to_fp32_second", lambda:x.to(torch.float32), details)
    sq = timed("square", lambda:xf2*xf2, details)
    mean = timed("mean_dim128", lambda:sq.mean(-1, True), details)
    eps_added = timed("add_eps", lambda:mean+eps, details)
    inv = timed("rsqrt", lambda:eps_added.rsqrt(), details)
    normalized = timed("normalize_multiply", lambda:xf*inv, details)
    weighted = timed("weight_multiply", lambda:normalized*weight.to(torch.float32), details)
    gf = timed("gate_to_fp32", lambda:g.reshape(x.shape).to(torch.float32), details)
    sigmoid = timed("sigmoid", lambda:gf.sigmoid(), details)
    product = timed("gate_multiply", lambda:weighted*sigmoid, details)
    output = timed("output_to_bf16", lambda:product.to(x.dtype), details)
    return output, details

for _ in range(2):
    exact_steps()
step_windows = []
for _ in range(7):
    value, steps = exact_steps()
    step_windows.append(steps)
    del value
record["step_windows"] = step_windows
record["step_medians"] = {step["name"]: {
    key: statistics.median(win[i][key] for win in step_windows)
    for key in ("wall_ms", "minor_faults", "system_cpu_ms")}
    for i, step in enumerate(step_windows[0])}
record["approx_full_fp32_tensor_bytes"] = x.numel()*4
record["max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
record["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
record["complete"] = True
save()
print("GATED_NORM_DIAG", args.model,
      {k:round(v["wall_ms"], 3) for k,v in record["norm_medians"].items()},
      "checks", checks, flush=True)
