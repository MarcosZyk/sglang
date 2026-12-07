"""Measure actual CPU runtime of the two A3B 4K KDA recurrent cores."""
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
LOCK = ROOT / "reports/servegen_evaluation/.pipeline.lock"
TRACE = ROOT / "reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
OUTROOT = ROOT / "reports/kda_system/core_occupancy_20261201"
parser = argparse.ArgumentParser()
parser.add_argument("--rep", type=int, required=True)
args = parser.parse_args()
assert 0 <= args.rep < 32
OUTROOT.mkdir(parents=True, exist_ok=True)
DEST = OUTROOT / f"occupancy_4k_rep{args.rep}.json"
assert not DEST.exists(), DEST

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(obj):
    temporary = DEST.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(obj, indent=2) + "\n")
    temporary.replace(DEST)

def threads():
    result = {}
    for entry in Path("/proc/self/task").iterdir():
        try:
            tid = int(entry.name)
            runtime, wait, slices = map(int, (entry / "schedstat").read_text().split())
            status = (entry / "status").read_text()
            allowed = next(line.split(":", 1)[1].strip() for line in status.splitlines()
                           if line.startswith("Cpus_allowed_list:"))
            result[tid] = (runtime, wait, slices, allowed)
        except (FileNotFoundError, ProcessLookupError):
            continue
    return result

def nrms(got, expected):
    a, b = got.float(), expected.float()
    return float((a - b).square().mean().sqrt() /
                 b.square().mean().sqrt().clamp_min(1e-12))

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
    libraries = {
        "baseline": cache / "kda_gpu_port_v7_20261201/kda_gpu_port_v7.so",
        "redesign": cache / "kda_cache_vecnorm_20261201/kda_cache_vecnorm.so",
        "pool": cache / "cpu_activation_pool_20261129/cpu_activation_pool_20261129.so",
    }
    torch.ops.load_library(str(libraries["baseline"]))
    torch.ops.load_library(str(libraries["redesign"]))
    raw = torch.load(TRACE, weights_only=True)
    q, k, v = (raw[name].contiguous() for name in ("q", "k", "v"))
    g = raw["g"].float().contiguous()
    beta = raw["beta"].float().contiguous()
    assert q.shape == k.shape == v.shape == g.shape == (4096, 32, 128)
    assert beta.shape == (4096, 32)
    prefix = g.view(64, 64, 32, 128).cumsum(1).view_as(g).contiguous()
    state = torch.zeros((1, 32, 128, 128), dtype=torch.float32)
    indices = torch.tensor([0], dtype=torch.int32)
    cu = torch.tensor([0, 4096], dtype=torch.int32)

    def baseline():
        return torch.ops.kda_gpu_port_v7.core_prefill_prefix(
            q, k, v, prefix, beta, state, indices, cu, 64, True, False, False
        )[0]

    def redesign():
        return torch.ops.kda_cache_vecnorm.reference(
            q, k, v, g, beta, state, indices, cu, 32, 7, 447
        )[0]

    ops = {"baseline": baseline, "redesign": redesign}
    spec = importlib.util.spec_from_file_location("cpu_activation_pool_20261129",
                                                  libraries["pool"])
    pool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pool)
    assert pool.install(1 << 20, 512 << 20)
    pool.reserve(q.numel() * q.element_size(), 4)
    pool.activate()

    state.zero_()
    ref = baseline().clone()
    ref_state = state.clone()
    state.zero_()
    alt = redesign().clone()
    alt_state = state.clone()
    validation = {
        "output_nrms": nrms(alt, ref),
        "state_nrms": nrms(alt_state, ref_state),
    }
    assert validation["output_nrms"] < 0.03, validation
    assert validation["state_nrms"] < 0.03, validation
    del ref, alt, ref_state, alt_state

    for name in ops:
        for _ in range(8):
            state.zero_()
            out = ops[name]()
            del out
    affinity = verify(64, cpus)

    def sample(name):
        state.zero_()
        before = threads()
        cpu_start = time.process_time_ns()
        wall_start = time.perf_counter_ns()
        out = ops[name]()
        wall_end = time.perf_counter_ns()
        cpu_end = time.process_time_ns()
        after = threads()
        del out
        wall_ns = wall_end - wall_start
        cpu_ns = cpu_end - cpu_start
        thread_rows = []
        for tid in sorted(before.keys() & after.keys()):
            start, end = before[tid], after[tid]
            runtime = end[0] - start[0]
            wait = end[1] - start[1]
            if runtime < 0 or wait < 0:
                continue
            thread_rows.append({
                "tid": tid,
                "allowed": end[3],
                "cpu_ms": runtime / 1e6,
                "runqueue_wait_ms": wait / 1e6,
                "slices": end[2] - start[2],
            })
        active = [row for row in thread_rows if row["cpu_ms"] >= 0.1]
        pinned_active = [row for row in active if row["allowed"].isdigit()
                         and int(row["allowed"]) in cpus]
        return {
            "arm": name,
            "wall_ms": wall_ns / 1e6,
            "process_cpu_ms": cpu_ns / 1e6,
            "effective_busy_cores": cpu_ns / wall_ns,
            "active_threads_0p1ms": len(active),
            "active_pinned_workers_0p1ms": len(pinned_active),
            "distinct_pinned_cpus_0p1ms": len({int(row["allowed"]) for row in pinned_active}),
            "thread_rows": thread_rows,
        }

    record = {
        "complete": False,
        "rep": args.rep,
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "geometry": {"tokens": 4096, "requests": 1, "heads": 32, "dimension": 128,
                     "baseline_chunk": 64, "redesign_chunk": 32, "workers": 64},
        "scope": "one recurrent-core call only; process CPU time / wall time is average CPU-core occupancy",
        "input": "trained A3B layer-0 4K numerical trace; zero initial state before every call",
        "source_sha256": sha(__file__),
        "trace_sha256": sha(TRACE),
        "binaries_sha256": {name: sha(path) for name, path in libraries.items()},
        "affinity": affinity,
        "validation": validation,
        "pool_before": dict(pool.stats()),
        "windows": [],
    }
    save(record)
    rng = random.Random(20261201 + args.rep)
    labels = ["baseline_A", "redesign_A", "baseline_B", "redesign_B"]
    for window in range(12):
        order = labels.copy()
        rng.shuffle(order)
        samples = {}
        for label in order:
            arm = label.split("_")[0]
            for _ in range(2):
                state.zero_()
                out = ops[arm]()
                del out
            samples[label] = sample(arm)
        record["windows"].append({"index": window, "order": order, "samples": samples})
        save(record)
        print("OCCUPANCY_WINDOW", args.rep, window,
              round(samples["baseline_A"]["wall_ms"], 3),
              round(samples["baseline_A"]["effective_busy_cores"], 2),
              round(samples["redesign_A"]["wall_ms"], 3),
              round(samples["redesign_A"]["effective_busy_cores"], 2), flush=True)

    record["pool_after"] = dict(pool.stats())
    assert record["pool_after"]["misses"] == record["pool_before"]["misses"]
    pool.deactivate()
    record["last_affinity"] = verify(64, cpus)
    record["complete"] = True
    record["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    save(record)
    print("KDA_CORE_OCCUPANCY_COMPLETE", DEST, flush=True)
