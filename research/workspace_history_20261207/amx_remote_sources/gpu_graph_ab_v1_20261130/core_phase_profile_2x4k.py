"""Instrument frozen V6 and AMX core on two sequential A3B 4K calls.

Observer clocks change latency. Phase data is for diagnosis only; speedups
must come from the uninstrumented A/B runs.
"""
from pathlib import Path
import argparse
import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
import random
import statistics
import sys
import time

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
HERE = ROOT / "research/kda_system/gpu_graph_ab_v1_20261130"
CACHE = ROOT / "research/kda_system/cache_tuning_20261111"
TRACE = ROOT / "reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
LOCK = ROOT / "reports/servegen_evaluation/.pipeline.lock"
PHASES = (
    "scratch_construct", "scratch_clear", "qk_normalize_and_gate_exp",
    "incoming_operand_production", "pack_fp32_state_to_bf16",
    "incoming_state_amx_gemm", "coefficients", "triangular_solve",
    "readout_correction_gemm", "bf16_output_store", "outgoing_bf16_pack",
    "fp32_state_decay", "outgoing_state_amx_gemm",
)
V6_PHASES = (
    "q_normalize", "k_normalize", "gate_prefix", "diagonal",
    "inter_coefficients_inverse", "recompute", "state_update", "readout",
)
parser = argparse.ArgumentParser()
parser.add_argument("--rep", type=int, required=True)
parser.add_argument("--roll-heads", type=int, default=0)
parser.add_argument("--roll-cpus", type=int, default=0)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
assert 0 <= args.rep < 32
assert 0 <= args.roll_heads < 32
assert 0 <= args.roll_cpus < 64
assert args.out.is_relative_to(ROOT / "reports/kda_system/gpu_graph_ab_v1_20261130")
args.out.mkdir(parents=True, exist_ok=True)
dest = args.out / f"core_phase_rep{args.rep}.json"
assert not dest.exists(), dest


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def summarize_workers(raw, envelope_ms):
    rows = raw.tolist()
    active = [row for row in rows if row[1] > row[0] and row[9] > 0]
    assert active, rows
    assert sum(int(row[9]) for row in active) == (4096 // 32) * 32
    critical = max(active, key=lambda row: row[4] + row[5])
    phases = {name: float(critical[10 + i]) * 1000 for i, name in enumerate(PHASES)}
    worker_ms = float(critical[5]) * 1000
    delay_ms = float(critical[4]) * 1000
    return dict(
        envelope_ms=envelope_ms,
        active_workers=len(active),
        total_chunk_tasks=sum(int(row[9]) for row in active),
        critical_worker=dict(
            task_lo=int(critical[0]), task_hi=int(critical[1]),
            cpu=int(critical[2]), tid=int(critical[3]),
            start_delay_ms=delay_ms, wall_ms=worker_ms,
            cpu_ms=float(critical[6]) * 1000,
            voluntary_switches=int(critical[7]),
            involuntary_switches=int(critical[8]),
            chunks=int(critical[9]),
            phases_ms=phases,
            unattributed_worker_ms=worker_ms - sum(phases.values()),
        ),
        envelope_outside_critical_worker_ms=envelope_ms - delay_ms - worker_ms,
        all_worker_cpu_ms=sum(float(row[6]) * 1000 for row in active),
    )


with LOCK.open("a+") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sys.path.insert(0, str(ROOT / "research/kda_system"))
    from balanced_affinity import configure, verify
    cpus = configure(64)
    if args.roll_cpus:
        cpus = cpus[args.roll_cpus:] + cpus[:args.roll_cpus]
        os.environ["OMP_PLACES"] = ",".join("{" + str(cpu) + "}" for cpu in cpus)
    import torch
    torch.set_grad_enabled(False)
    torch.set_num_threads(64)
    torch.set_num_interop_threads(1)

    normal_source = CACHE / "kda_cache.cpp"
    profile_source = CACHE / "kda_cache_profile.cpp"
    assert profile_source.read_text().replace("kda_cache_profile", "kda_cache") == normal_source.read_text()
    v6_so = ROOT / ".cache/torch_extensions/kda_gpu_port_v6_20261130/kda_gpu_port_v6_20261130.so"
    normal_so = ROOT / ".cache/torch_extensions/kda_cache_20261111/kda_cache.so"
    profile_so = ROOT / ".cache/torch_extensions/kda_cache_profile_20261111/kda_cache_profile.so"
    pool_so = ROOT / ".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so"
    for binary in (v6_so, normal_so, profile_so):
        torch.ops.load_library(str(binary))
    raw = torch.load(TRACE, weights_only=True)
    q, k, v = (raw[name].contiguous() for name in ("q", "k", "v"))
    g = raw["g"].float().contiguous()
    beta = raw["beta"].float().contiguous()
    T, H, D = q.shape
    assert (T, H, D) == (4096, 32, 128)
    assert k.shape == v.shape == g.shape == q.shape and beta.shape == (T, H)
    if args.roll_heads:
        q, k, v, g = (torch.roll(x, args.roll_heads, 1).contiguous() for x in (q, k, v, g))
        beta = torch.roll(beta, args.roll_heads, 1).contiguous()
    prefix = g.view(64, 64, H, D).cumsum(dim=1).view_as(g).contiguous()
    state = torch.zeros((1, H, D, D), dtype=torch.float32)
    idx = torch.tensor([0], dtype=torch.int32)
    cu = torch.tensor([0, T], dtype=torch.int32)

    def reset():
        state.zero_()

    def v6(profile):
        return torch.ops.kda_gpu_port_v6.core_prefill_prefix(
            q, k, v, prefix, beta, state, idx, cu, 64, True, False, profile)

    def amx(profile):
        namespace = torch.ops.kda_cache_profile if profile else torch.ops.kda_cache
        return namespace.reference(q, k, v, g, beta, state, idx, cu, 32, 7, 447)

    # A profiling namespace is required to be bitwise equivalent to the frozen
    # uninstrumented one on the same two-call state progression.
    validation = {}
    for label, fn in (("v6", v6), ("amx", amx)):
        reset()
        expected = []
        for _ in range(2):
            output = fn(False)[0]
            expected.append(output.clone())
        expected_state = state.clone()
        reset()
        actual = []
        for _ in range(2):
            output = fn(True)[0]
            actual.append(output.clone())
        validation[label] = dict(
            first_output_bitwise=bool(torch.equal(expected[0], actual[0])),
            second_output_bitwise=bool(torch.equal(expected[1], actual[1])),
            state_bitwise=bool(torch.equal(expected_state, state)),
        )
        assert all(validation[label].values()), (label, validation[label])
    spec = importlib.util.spec_from_file_location("cpu_activation_pool_20261129", pool_so)
    pool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pool)
    assert pool.install(1 << 20, 512 << 20)
    output_bytes = q.numel() * q.element_size()
    pool.reserve(output_bytes, 4)
    pool.activate()

    result = dict(
        complete=False, rep=args.rep, started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        input="captured trained A3B layer-0 4096-token trace; two sequential 4K core calls",
        geometry=dict(T_per_forward=T, forwards=2, H=H, D=D, B=1, threads=64,
                      baseline_C=64, amx_C=32, amx_mode=7, amx_tune=447,
                      head_roll=args.roll_heads, cpu_roll=args.roll_cpus),
        phase_names=list(PHASES), v6_phase_names=list(V6_PHASES),
        observer_only=True, source_sha256=sha(Path(__file__)),
        normal_core_source_sha256=sha(normal_source),
        profile_core_source_sha256=sha(profile_source),
        trace_sha256=sha(TRACE),
        binaries_sha256={str(x.relative_to(ROOT)): sha(x) for x in
                         (v6_so, normal_so, profile_so, pool_so)},
        affinity=verify(64, cpus), validation=validation,
        samples=[], pool_before=dict(pool.stats()),
    )
    write_json(dest, result)
    rng = random.Random(20261201 + args.rep)
    for sample in range(7):
        order = ["v6", "amx"]
        rng.shuffle(order)
        observation = dict(index=sample, order=order, arms={})
        for label in order:
            fn = v6 if label == "v6" else amx
            for _ in range(2):
                reset()
                fn(True)
                fn(True)
            reset()
            calls = []
            misses_before = pool.stats()["misses"]
            for forward in range(2):
                t0 = time.perf_counter_ns()
                response = fn(True)
                envelope_ms = (time.perf_counter_ns() - t0) / 1e6
                if label == "v6":
                    stats = response[2]
                    assert stats is not None and stats.numel() == 8
                    calls.append(dict(
                        forward=forward, envelope_ms=envelope_ms,
                        phases_ms={name: float(value) * 1000 for name, value
                                   in zip(V6_PHASES, stats.tolist())},
                    ))
                else:
                    profile = torch.ops.kda_cache_profile.get_profile()
                    calls.append(dict(forward=forward,
                                      **summarize_workers(profile, envelope_ms)))
            misses_after = pool.stats()["misses"]
            assert misses_after == misses_before
            observation["arms"][label] = dict(calls=calls, pool_misses=0)
        result["samples"].append(observation)
        write_json(dest, result)
        print("CORE_PHASE", args.rep, sample,
              round(sum(x["envelope_ms"] for x in observation["arms"]["v6"]["calls"]), 3),
              round(sum(x["envelope_ms"] for x in observation["arms"]["amx"]["calls"]), 3),
              flush=True)
    pool.deactivate()
    result["pool_after"] = dict(pool.stats())
    result["last_affinity"] = verify(64, cpus)
    result["complete"] = True
    result["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    write_json(dest, result)
    print("CORE_PHASE_COMPLETE", args.rep, flush=True)
