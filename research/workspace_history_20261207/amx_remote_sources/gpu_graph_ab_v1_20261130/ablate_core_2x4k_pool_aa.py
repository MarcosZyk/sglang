"""Controlled A3B two-by-4K recurrent-core ablation against frozen V6.

The input is the captured trained A3B layer-0 4096-token numerical trace,
run in two sequential 4096-token calls with one persistent state. This diagnoses\nthe core at the serving call shape, not a complete 8K serving run.
Each process is an independent replicate, and each arm resets the FP32 state
outside the timing interval. Output allocation and packing remain inside.
"""
from pathlib import Path
import argparse
import datetime
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import random
import resource
import statistics
import sys
import time

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
SOURCE = ROOT / "research/kda_system/gpu_graph_ab_v1_20261130/ablate_core_2x4k_pool_aa.py"
TRACE = ROOT / "reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
LOCK = ROOT / "reports/servegen_evaluation/.pipeline.lock"
parser = argparse.ArgumentParser()
parser.add_argument("--rep", type=int, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
assert 0 <= args.rep < 16
assert args.out.is_relative_to(ROOT / "reports/kda_system/gpu_graph_ab_v1_20261130")
args.out.mkdir(parents=True, exist_ok=True)
dest = args.out / f"core_ablation_2x4k_pool_aa_rep{args.rep}.json"
assert not dest.exists(), dest


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def numeric_error(got, expected):
    delta = got.double() - expected.double()
    scale = expected.double().square().mean().sqrt().clamp_min(1e-12)
    return dict(
        finite=bool(torch.isfinite(got).all()),
        normalized_rms=float(delta.square().mean().sqrt() / scale),
        max_abs=float(delta.abs().max()),
        bitwise=bool(torch.equal(got, expected)),
    )


with LOCK.open("a+") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sys.path.insert(0, str(ROOT / "research/kda_system"))
    from balanced_affinity import configure, verify

    cpus = configure(64)
    import torch

    torch.set_grad_enabled(False)
    torch.set_num_threads(64)
    torch.set_num_interop_threads(1)
    baseline_so = ROOT / ".cache/torch_extensions/kda_gpu_port_v6_20261130/kda_gpu_port_v6_20261130.so"
    candidate_so = ROOT / ".cache/torch_extensions/kda_cache_20261111/kda_cache.so"
    torch.ops.load_library(str(baseline_so))
    torch.ops.load_library(str(candidate_so))
    affinity = verify(64, cpus)
    raw = torch.load(TRACE, weights_only=True)
    trace_len = raw["q"].shape[0]
    assert trace_len == 4096, trace_len
    ids = torch.arange(4096)
    q, k, v = (raw[name][ids].contiguous() for name in ("q", "k", "v"))
    g = raw["g"][ids].float().contiguous()
    beta = raw["beta"][ids].float().contiguous()
    H = int(q.shape[1])
    assert q.shape == k.shape == v.shape == g.shape == (4096, H, 128)
    assert beta.shape == (4096, H)
    # Exactly one sequence, so GPU C64 prefix scans restart at each 64-token tile.
    prefix = g.view(64, 64, H, 128).cumsum(dim=1).view_as(g).contiguous()
    state = torch.zeros((1, H, 128, 128), dtype=torch.float32)
    idx = torch.tensor([0], dtype=torch.int32)
    cu = torch.tensor([0, 4096], dtype=torch.int32)

    def reset():
        state.zero_()

    def gpu_flow():
        return torch.ops.kda_gpu_port_v6.core_prefill_prefix(
            q, k, v, prefix, beta, state, idx, cu, 64, True, False, False
        )[0]

    def amx(C, tune):
        return torch.ops.kda_cache.reference(
            q, k, v, g, beta, state, idx, cu, C, 7, tune
        )[0]

    # tune=447: cache bits 8=direct BF16, 4=register coefficients,
    # 1=row-resident solve, with the frozen low five implementation flags.
    configs = {
        "gpu_flow_A": dict(kind="gpu_flow", C=64, tune=None),
        "gpu_flow_B": dict(kind="gpu_flow", C=64, tune=None),
        "amx_C16": dict(kind="amx", C=16, tune=447),
        "amx_C32_selected": dict(kind="amx", C=32, tune=447),
        "amx_C32_selected_B": dict(kind="amx", C=32, tune=447),
        "amx_C64": dict(kind="amx", C=64, tune=447),
        "amx_C128": dict(kind="amx", C=128, tune=447),
        "amx_C32_no_direct_bf16": dict(kind="amx", C=32, tune=191),
        "amx_C32_no_reg_coeff": dict(kind="amx", C=32, tune=319),
        "amx_C32_no_row_solve": dict(kind="amx", C=32, tune=415),
    }

    def one(name):
        cfg = configs[name]
        return gpu_flow() if cfg["kind"] == "gpu_flow" else amx(cfg["C"], cfg["tune"])

    def call(name, capture=False):
        first = one(name)
        if capture:
            first = first.clone()
        else:
            del first
        second = one(name)
        return (first, second) if capture else second

    record = dict(
        complete=False,
        rep=args.rep,
        started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        input="trained A3B layer-0 trace, two sequential 4096-token forwards with persistent FP32 state",
        geometry=dict(T_per_forward=4096, forwards=2, total_T=8192, H=H, D=128, B=1, threads=64),
        trace_sha256=sha(TRACE),
        source_sha256=sha(SOURCE),
        baseline_binary_sha256=sha(baseline_so),
        candidate_binary_sha256=sha(candidate_so),
        affinity=affinity,
        configs=configs,
        validation={},
        windows=[],
    )
    write_json(dest, record)
    reset()
    reference = torch.cat(call("gpu_flow_A", capture=True), dim=0)
    reference_state = state.clone()
    for name in configs:
        reset()
        output = torch.cat(call(name, capture=True), dim=0)
        output_error = numeric_error(output, reference)
        state_error = numeric_error(state, reference_state)
        record["validation"][name] = dict(output=output_error, state=state_error)
        assert output_error["finite"] and state_error["finite"], (name, output_error, state_error)
        assert output_error["normalized_rms"] < 0.03, (name, output_error)
        assert state_error["normalized_rms"] < 0.03, (name, state_error)
    # Match serving's pre-touched activation-buffer reuse. The earlier unpooled
    # screen faulted roughly 49,000 pages per arm and is only exploratory.
    pool_so = ROOT / ".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so"
    spec = importlib.util.spec_from_file_location("cpu_activation_pool_20261129", pool_so)
    pool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pool)
    assert pool.install(1 << 20, 512 << 20)
    output_bytes = q.numel() * q.element_size()
    assert output_bytes == 4096 * H * 128 * 2
    pool.reserve(output_bytes, 4)
    pool.activate()
    record["pool_binary_sha256"] = sha(pool_so)
    record["pool_before"] = dict(pool.stats())
    write_json(dest, record)

    rng = random.Random(20261130 + args.rep)
    for window in range(11):
        misses_before = pool.stats()["misses"]
        order = list(configs)
        rng.shuffle(order)
        samples = {}
        for name in order:
            for _ in range(2):
                reset()
                call(name)
            times = []
            before = resource.getrusage(resource.RUSAGE_SELF)
            for _ in range(3):
                reset()
                begin = time.perf_counter_ns()
                call(name)
                times.append((time.perf_counter_ns() - begin) / 1e6)
            after = resource.getrusage(resource.RUSAGE_SELF)
            samples[name] = dict(
                times_ms=times,
                median_ms=statistics.median(times),
                minor_faults=after.ru_minflt - before.ru_minflt,
                process_cpu_ms=((after.ru_utime + after.ru_stime) -
                                (before.ru_utime + before.ru_stime)) * 1000,
            )
        misses_after = pool.stats()["misses"]
        record["windows"].append(dict(index=window, order=order, samples=samples,
                                      pool_misses=misses_after - misses_before))
        write_json(dest, record)
        assert misses_after == misses_before, ("unexpected timed pool miss", window,
                                               misses_after - misses_before)
        print("CORE_ABLATION_2X4K_POOL_AA", args.rep, window,
              round(samples["gpu_flow_A"]["median_ms"], 3),
              round(samples["amx_C32_selected"]["median_ms"], 3), flush=True)

    record["last_affinity"] = verify(64, cpus)
    pool.deactivate()
    record["pool_after"] = dict(pool.stats())
    record["complete"] = True
    record["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    write_json(dest, record)
    print("CORE_ABLATION_2X4K_POOL_AA_COMPLETE", args.rep, flush=True)
