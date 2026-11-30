"""A3B 4K two-by-two ablation: GPU-flow/AMX graph and C32/C64."""
from pathlib import Path
import argparse
import datetime
import fcntl
import hashlib
import importlib.util
import json
import random
import statistics
import sys
import time

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
TRACE = ROOT / "reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
LOCK = ROOT / "reports/servegen_evaluation/.pipeline.lock"
OUT = ROOT / "reports/kda_system/motivation_20261201"
parser = argparse.ArgumentParser()
parser.add_argument("--rep", type=int, required=True)
args = parser.parse_args()
assert 0 <= args.rep < 32
OUT.mkdir(parents=True, exist_ok=True)
dest = OUT / f"chunk_graph_4k_rep{args.rep}.json"
assert not dest.exists(), dest

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(obj):
    temp = dest.with_suffix(".json.tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n")
    temp.replace(dest)

def difference(got, expected):
    a, b = got.float(), expected.float()
    delta = a - b
    return {
        "nrms": float(delta.square().mean().sqrt() /
                      b.square().mean().sqrt().clamp_min(1e-12)),
        "max_abs": float(delta.abs().max()),
        "finite": bool(torch.isfinite(got).all()),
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

    cache = ROOT / ".cache/torch_extensions"
    binaries = {
        "gpu_flow": cache / "kda_gpu_port_v7_20261201/kda_gpu_port_v7.so",
        "amx": cache / "kda_cache_vecnorm_20261201/kda_cache_vecnorm.so",
        "pool": cache / "cpu_activation_pool_20261129/cpu_activation_pool_20261129.so",
    }
    torch.ops.load_library(str(binaries["gpu_flow"]))
    torch.ops.load_library(str(binaries["amx"]))
    raw = torch.load(TRACE, weights_only=True)
    q, k, v = (raw[name].contiguous() for name in ("q", "k", "v"))
    g = raw["g"].float().contiguous()
    beta = raw["beta"].float().contiguous()
    T, H, D = q.shape
    assert (T, H, D) == (4096, 32, 128)
    assert k.shape == v.shape == g.shape == q.shape
    assert beta.shape == (T, H)
    prefix = {
        C: g.view(T // C, C, H, D).cumsum(1).view_as(g).contiguous()
        for C in (32, 64)
    }
    state = torch.zeros((1, H, D, D), dtype=torch.float32)
    idx = torch.tensor([0], dtype=torch.int32)
    cu = torch.tensor([0, T], dtype=torch.int32)

    def call(arm):
        graph, chunk = arm.split("_c")
        C = int(chunk)
        if graph == "gpu":
            return torch.ops.kda_gpu_port_v7.core_prefill_prefix(
                q, k, v, prefix[C], beta, state, idx, cu,
                C, True, False, False,
            )[0]
        return torch.ops.kda_cache_vecnorm.reference(
            q, k, v, g, beta, state, idx, cu, C, 7, 447
        )[0]

    arms = ("gpu_c64", "gpu_c32", "amx_c64", "amx_c32")
    spec = importlib.util.spec_from_file_location("cpu_activation_pool_20261129",
                                                  binaries["pool"])
    pool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pool)
    assert pool.install(1 << 20, 512 << 20)
    pool.reserve(q.numel() * q.element_size(), 4)
    pool.activate()

    state.zero_()
    ref = call("gpu_c64").clone()
    ref_state = state.clone()
    validation = {}
    for arm in arms:
        state.zero_()
        output = call(arm)
        validation[arm] = {
            "output": difference(output, ref),
            "state": difference(state, ref_state),
        }
        assert all(row["finite"] and row["nrms"] < 0.03
                   for row in validation[arm].values()), (arm, validation[arm])
    del ref, ref_state, output
    for arm in arms:
        for _ in range(6):
            state.zero_()
            output = call(arm)
            del output

    def measure(arm):
        state.zero_()
        cpu0 = time.process_time_ns()
        wall0 = time.perf_counter_ns()
        output = call(arm)
        wall1 = time.perf_counter_ns()
        cpu1 = time.process_time_ns()
        del output
        wall_ns = wall1 - wall0
        cpu_ns = cpu1 - cpu0
        return {
            "wall_ms": wall_ns / 1e6,
            "process_cpu_ms": cpu_ns / 1e6,
            "effective_busy_cores": cpu_ns / wall_ns,
        }

    record = {
        "complete": False,
        "rep": args.rep,
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "geometry": {"tokens": T, "requests": 1, "heads": H, "dimension": D,
                     "worker_cores": 64},
        "scope": "one recurrent-core call; gpu_c64 and amx_c32 are the serving arms",
        "input": "trained A3B layer-0 4K numerical trace; zero initial FP32 state",
        "source_sha256": sha(__file__),
        "trace_sha256": sha(TRACE),
        "binaries_sha256": {name: sha(path) for name, path in binaries.items()},
        "affinity": verify(64, cpus),
        "validation": validation,
        "pool_before": dict(pool.stats()),
        "windows": [],
    }
    save(record)
    rng = random.Random(20261202 + args.rep)
    for window in range(12):
        order = list(arms)
        rng.shuffle(order)
        rows = {}
        for arm in order:
            state.zero_()
            output = call(arm)
            del output
            rows[arm] = [measure(arm), measure(arm)]
        record["windows"].append({"index": window, "order": order, "samples": rows})
        save(record)
        print("GRAPH_CHUNK_WINDOW", args.rep, window,
              *(round(statistics.median(row["wall_ms"] for row in rows[arm]), 3)
                for arm in arms), flush=True)

    record["pool_after"] = dict(pool.stats())
    assert record["pool_after"]["misses"] == record["pool_before"]["misses"]
    pool.deactivate()
    record["complete"] = True
    record["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    save(record)
    print("GRAPH_CHUNK_ABLATION_COMPLETE", dest, flush=True)
