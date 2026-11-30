"""Observer-only current V7/AVX-512 AMX recurrent-core phases on A3B 4K."""
from pathlib import Path
import argparse
import datetime
import fcntl
import hashlib
import importlib.util
import json
import random
import sys
import time

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
TRACE = ROOT / "reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
LOCK = ROOT / "reports/servegen_evaluation/.pipeline.lock"
OUT = ROOT / "reports/kda_system/motivation_20261201"
AMX_PHASES = (
    "scratch_construct", "scratch_clear", "qk_normalize_and_gate_exp",
    "incoming_operand_production", "pack_fp32_state_to_bf16",
    "incoming_state_amx_gemm", "coefficients", "triangular_solve",
    "readout_correction_gemm", "bf16_output_store", "outgoing_bf16_pack",
    "fp32_state_decay", "outgoing_state_amx_gemm",
)
GPU_PHASES = (
    "q_normalize", "k_normalize", "gate_prefix", "diagonal",
    "inter_coefficients_inverse", "recompute", "state_update", "readout",
)
parser = argparse.ArgumentParser()
parser.add_argument("--rep", type=int, required=True)
args = parser.parse_args()
assert 0 <= args.rep < 32
OUT.mkdir(parents=True, exist_ok=True)
dest = OUT / f"graph_phase_4k_rep{args.rep}.json"
assert not dest.exists(), dest


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(data):
    temp = dest.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(dest)


def difference(got, expected):
    a, b = got.float(), expected.float()
    return float((a - b).square().mean().sqrt() /
                 b.square().mean().sqrt().clamp_min(1e-12))


def profile_worker(raw, envelope_ms, chunk):
    rows = raw.tolist()
    active = [r for r in rows if r[1] > r[0] and r[9] > 0]
    assert len(active) == 32
    assert sum(int(r[9]) for r in active) == 4096 // chunk * 32
    critical = max(active, key=lambda r: r[4] + r[5])
    return {
        "envelope_ms": envelope_ms,
        "active_workers": len(active),
        "total_head_chunks": sum(int(r[9]) for r in active),
        "critical_worker": {
            "worker": int(critical[0]),
            "cpu": int(critical[2]),
            "start_delay_ms": float(critical[4]) * 1000,
            "wall_ms": float(critical[5]) * 1000,
            "cpu_ms": float(critical[6]) * 1000,
            "phases_ms": {
                phase: float(critical[10 + i]) * 1000
                for i, phase in enumerate(AMX_PHASES)
            },
        },
        "all_worker_cpu_ms": sum(float(r[6]) * 1000 for r in active),
    }


with LOCK.open("a+") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sys.path.insert(0, str(ROOT / "research/kda_system"))
    from balanced_affinity import configure, verify
    cpus = configure(64)
    import torch
    torch.set_grad_enabled(False)
    torch.set_num_threads(64)
    torch.set_num_interop_threads(1)
    binaries = {
        "gpu": ROOT / ".cache/torch_extensions/kda_gpu_port_v7_20261201/kda_gpu_port_v7.so",
        "amx": ROOT / ".cache/torch_extensions/kda_cache_vecnorm_20261201/kda_cache_vecnorm.so",
        "amx_profile": ROOT / ".cache/torch_extensions/kda_cache_vecnorm_profile_20261201/kda_cache_vecnorm_profile.so",
        "pool": ROOT / ".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so",
    }
    for name in ("gpu", "amx", "amx_profile"):
        torch.ops.load_library(str(binaries[name]))
    raw = torch.load(TRACE, weights_only=True)
    q, k, v = (raw[name].contiguous() for name in ("q", "k", "v"))
    g = raw["g"].float().contiguous()
    beta = raw["beta"].float().contiguous()
    assert q.shape == k.shape == v.shape == g.shape == (4096, 32, 128)
    assert beta.shape == (4096, 32)
    prefix = g.view(64, 64, 32, 128).cumsum(1).view_as(g).contiguous()
    state = torch.zeros((1, 32, 128, 128), dtype=torch.float32)
    idx = torch.tensor([0], dtype=torch.int32)
    cu = torch.tensor([0, 4096], dtype=torch.int32)

    def reset():
        state.zero_()

    def gpu(profile):
        return torch.ops.kda_gpu_port_v7.core_prefill_prefix(
            q, k, v, prefix, beta, state, idx, cu, 64, True, False, profile)

    def amx(chunk, profile):
        op = (torch.ops.kda_cache_vecnorm_profile if profile
              else torch.ops.kda_cache_vecnorm)
        return op.reference(q, k, v, g, beta, state, idx, cu,
                            chunk, 7, 447)

    reset()
    ref = gpu(False)[0].clone()
    ref_state = state.clone()
    validation = {}
    for arm in ("gpu", "amx_c64", "amx_c32"):
        chunk = 64 if arm.endswith("c64") else 32
        reset()
        normal = gpu(False)[0].clone() if arm == "gpu" else amx(chunk, False)[0].clone()
        normal_state = state.clone()
        reset()
        profiled = gpu(True)[0].clone() if arm == "gpu" else amx(chunk, True)[0].clone()
        validation[arm] = {
            "normal_profile_output_bitwise": bool(torch.equal(normal, profiled)),
            "normal_profile_state_bitwise": bool(torch.equal(normal_state, state)),
            "output_nrms_vs_gpu": difference(profiled, ref),
            "state_nrms_vs_gpu": difference(state, ref_state),
        }
        assert validation[arm]["normal_profile_output_bitwise"]
        assert validation[arm]["normal_profile_state_bitwise"]
        assert validation[arm]["output_nrms_vs_gpu"] < 0.03
        assert validation[arm]["state_nrms_vs_gpu"] < 0.03
    del ref, ref_state, normal, normal_state, profiled

    spec = importlib.util.spec_from_file_location("cpu_activation_pool_20261129",
                                                  binaries["pool"])
    pool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pool)
    assert pool.install(1 << 20, 512 << 20)
    pool.reserve(q.numel() * q.element_size(), 4)
    pool.activate()
    for arm in ("gpu", "amx_c64", "amx_c32"):
        for _ in range(4):
            reset()
            if arm == "gpu":
                gpu(True)
            else:
                amx(64 if arm.endswith("c64") else 32, True)
    record = {
        "complete": False,
        "rep": args.rep,
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "scope": "one 4K recurrent-core call; observer-only phase clocks",
        "geometry": {"tokens": 4096, "heads": 32, "dimension": 128,
                     "worker_cores": 64},
        "source_sha256": sha(__file__),
        "trace_sha256": sha(TRACE),
        "binaries_sha256": {name: sha(path) for name, path in binaries.items()},
        "affinity": verify(64, cpus),
        "validation": validation,
        "gpu_phases": GPU_PHASES,
        "amx_phases": AMX_PHASES,
        "pool_before": dict(pool.stats()),
        "windows": [],
    }
    save(record)
    rng = random.Random(20261202 + args.rep)
    for i in range(7):
        order = ["gpu", "amx_c64", "amx_c32"]
        rng.shuffle(order)
        arms = {}
        for arm in order:
            for _ in range(2):
                reset()
                if arm == "gpu":
                    gpu(True)
                else:
                    amx(64 if arm.endswith("c64") else 32, True)
            reset()
            t0 = time.perf_counter_ns()
            result = gpu(True) if arm == "gpu" else amx(
                64 if arm.endswith("c64") else 32, True)
            envelope_ms = (time.perf_counter_ns() - t0) / 1e6
            if arm == "gpu":
                stats = result[2]
                assert stats is not None and stats.numel() == 8
                arms[arm] = {
                    "envelope_ms": envelope_ms,
                    "phases_ms": {
                        phase: float(value) * 1000
                        for phase, value in zip(GPU_PHASES, stats.tolist())
                    },
                }
            else:
                worker_profile = torch.ops.kda_cache_vecnorm_profile.get_profile()
                arms[arm] = profile_worker(
                    worker_profile, envelope_ms,
                    64 if arm.endswith("c64") else 32)
            del result
        record["windows"].append({"index": i, "order": order, "arms": arms})
        save(record)
        print("GRAPH_PHASE", args.rep, i,
              *(round(arms[a]["envelope_ms"], 3)
                for a in ("gpu", "amx_c64", "amx_c32")), flush=True)
    record["pool_after"] = dict(pool.stats())
    assert record["pool_after"]["misses"] == record["pool_before"]["misses"]
    pool.deactivate()
    record["complete"] = True
    record["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    save(record)
    print("GRAPH_PHASE_COMPLETE", dest, flush=True)
