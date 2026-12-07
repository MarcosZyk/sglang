"""Selected fresh-process B4/marker16 idle confirmation; frozen dimensions.

No build. Loads the frozen primary KDA and existing aligned diagnostic probe.
A serialized orchestration parent must hold the common pipeline lock and pause
standby model services for this entire subprocess, as in the cache pilot.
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
parser = argparse.ArgumentParser()
parser.add_argument("--calls", type=int, default=20)
parser.add_argument("--windows", type=int, default=2)
parser.add_argument("--rep", type=int, choices=[1, 2], default=1)
parser.add_argument("--binding-only", action="store_true")
args = parser.parse_args()
assert args.calls >= 20 and args.calls % 20 == 0 and args.windows >= 1
assert args.rep >= 0
ROOT = Path("/workspace")
OUT = ROOT / "reports/kda_system/flow_exploration_20261110"
primary_plan_path = OUT / "final_plan.json"
primary_plan = json.loads(primary_plan_path.read_text())
confirmation_plan_path = OUT / "idle_confirmation_plan.json"
confirmation_plan = json.loads(confirmation_plan_path.read_text())
assert confirmation_plan["frozen_before_confirmation"] and confirmation_plan["fresh_reps"] == [1, 2]
assert args.calls == 20 and args.windows == 2, "Confirmation dimensions are frozen"
for rel, expected in confirmation_plan["hashes"].items():
    assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == expected, ("Confirmation dependency changed", rel)
for name, expected in confirmation_plan["absolute_dependency_hashes"].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, ("Installed dependency changed", name)

paths = [
    "research/kda_system/kda_flow.cpp",
    "research/kda_system/kda_flow_pool.inc",
    "research/kda_system/kda_flow_decode.inc",
    "research/kda_system/kda_flow_prefill.inc",
    "research/kda_system/kda_flow_balanced.inc",
    "research/kda_system/balanced_affinity.py",
    ".cache/affinity_probe/probe.so",
    ".cache/torch_extensions/kda_flow/kda_flow.so",
    "reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt",
]
hashes = {}
for rel in paths:
    actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
    assert actual == primary_plan["hashes"][rel], ("Frozen primary changed", rel)
    hashes[rel] = actual
probe_hashes = {
    "research/kda_system/kda_executor_probe.cpp":
        "948f86c4649687e15863041bb8692078bd7585767e2d672274b4a246f44f0075",
    ".cache/torch_extensions/kda_executor_probe/kda_executor_probe.so":
        "b811dec309204c74b2b2f2718b3fd64ac968398a2e2d6338b0b78bbdf6d90403",
}
for rel, expected in probe_hashes.items():
    actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
    assert actual == expected, ("Aligned v2 probe changed", rel)
    hashes[rel] = actual
from balanced_affinity import configure, verify
CORES = 64
assert "torch" not in sys.modules, "Binding policy must be configured before the first Torch import"
entry_affinity = sorted(os.sched_getaffinity(0))
cpus = configure(CORES)
os.environ["OMP_PROC_BIND"] = "false"
os.environ["SGLANG_CPU_OMP_THREADS_BIND"] = ",".join(map(str, cpus))
pre_torch_affinity = sorted(os.sched_getaffinity(0))
assert pre_torch_affinity == sorted(cpus)
# Freeze both the installed CPU extension and Python loading paths.
sg_hashes = {
    "/opt/.venv/lib/python3.12/site-packages/sgl_kernel/__init__.py":
        "ee4d1b90b20caee7576d0f73dbe0daba6fcfc459aa6b4ea5aaa4fd5d1ea78774",
    "/opt/.venv/lib/python3.12/site-packages/sgl_kernel/load_utils.py":
        "70759ca793c2bd60b5d5f6eb5727d770db6a33fc89ff4806f7be50d5423a637d",
    "/opt/.venv/lib/python3.12/site-packages/sgl_kernel/common_ops.cpython-312-x86_64-linux-gnu.so":
        "acffa1ab3f4e0e12dbdc88dee60b2c73c29e35fa9aa117c7ce8e0637aec0c236",
}
for name, expected in sg_hashes.items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, ("SG loading dependency changed", name)
import torch
torch.set_num_threads(CORES)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
assert torch.version.cuda is None, "Existing CPU Torch is required"
post_torch_affinity = sorted(os.sched_getaffinity(0))
assert post_torch_affinity == sorted(cpus), "Unexpected automatic caller binding before SG init"
import sgl_kernel
assert str(Path(sgl_kernel.common_ops.__file__)) in sg_hashes
post_sg_import_affinity = sorted(os.sched_getaffinity(0))
assert post_sg_import_affinity == sorted(cpus), "Preserve broad selected mask before libnuma parsing"
import ctypes
numa = ctypes.CDLL("libnuma.so.1")
numa.numa_parse_cpustring.argtypes = [ctypes.c_char_p]
numa.numa_parse_cpustring.restype = ctypes.c_void_p
numa.numa_bitmask_free.argtypes = [ctypes.c_void_p]
pointer = numa.numa_parse_cpustring(",".join(map(str, cpus)).encode())
assert pointer, "Do not call SG init with a NULL libnuma CPU parser result"
numa.numa_bitmask_free(pointer)
torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str, cpus)))
manual_affinity = verify(CORES, cpus)
torch.ops.load_library(str(ROOT / ".cache/torch_extensions/kda_executor_probe/kda_executor_probe.so"))
manual_omp_mapping = torch.ops.kda_executor_probe.omp_mapping(CORES).tolist()
assert [row[0] for row in manual_omp_mapping] == list(range(CORES))
assert sorted(row[2] for row in manual_omp_mapping) == sorted(cpus)
assert all(row[3] == 1 and row[4] == CORES for row in manual_omp_mapping)
# SG init groups its actual logical-worker assignment in ascending CPU order.
# Record and require that model-launch order, not merely the same CPU set.
assert [row[2] for row in manual_omp_mapping] == sorted(cpus), manual_omp_mapping
gomp_paths = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines() if "libgomp" in line})
assert len(gomp_paths) == 1
gomp = ctypes.CDLL(gomp_paths[0])
gomp.omp_get_proc_bind.restype = ctypes.c_int
gomp.omp_get_num_places.restype = ctypes.c_int
assert gomp.omp_get_proc_bind() == 0
binding = {
    "complete": True, "model_binding_policy": "OMP_PROC_BIND=false; SGLang CPU init owns singleton binding",
    "entry_affinity": entry_affinity, "pre_torch_affinity": pre_torch_affinity,
    "post_torch_affinity": post_torch_affinity, "post_sg_import_affinity": post_sg_import_affinity,
    "parser_pre_sginit_nonnull": True, "caller_mask_after_sginit": sorted(os.sched_getaffinity(0)),
    "requested_pool_places_order": cpus, "actual_omp_logical_worker_cpu_order": [r[2] for r in manual_omp_mapping],
    "manual_omp_mapping": manual_omp_mapping, "verified_affinity": manual_affinity,
    "gomp_proc_bind": gomp.omp_get_proc_bind(), "gomp_num_places": gomp.omp_get_num_places(),
    "gomp_paths": gomp_paths, "sg_loading_dependencies_sha256": sg_hashes,
    "known_cache_pilot_difference": "Cache pilot uses binding=true and round-robin OMP worker order; model/idle use false plus ascending SG order",
    "manual_reorder_is_conditional_followup": "Same false policy and existing TIDs, per-TID singleton round-robin rebinding outside timing; not performed here",
}
if args.binding_only:
    binding_path = OUT / f"idle_confirmation_binding_preflight_r{args.rep}.json"
    assert not binding_path.exists()
    binding["worker_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    binding["kda_or_marker_benchmark_executed"] = False
    binding_path.write_text(json.dumps(binding, indent=2) + "\n")
    print("IDLE MANUAL BINDING PREFLIGHT PASS", str(binding_path), flush=True)
    raise SystemExit(0)
torch.ops.load_library(str(ROOT / ".cache/torch_extensions/kda_flow/kda_flow.so"))
seed = primary_plan["seed"] + 730 + args.rep
rng = random.Random(seed)
result_path = OUT / f"idle_confirmation_r{args.rep}.json"
plan_path = OUT / f"idle_confirmation_plan_r{args.rep}.json"
assert not result_path.exists() and not plan_path.exists()
conditions = [
    {"name": "no_delay", "delay_ms": 0, "order": "no_delay"},
    {"name": "idle20ms_before_add", "delay_ms": 20, "order": "before_add"},
]
plan = {
    "frozen_before_execution": True,
    "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "cores": CORES, "seed": seed, "rep": args.rep,
    "model_launch_binding": binding,
    "calls_per_window": args.calls, "windows": args.windows,
    "conditions": conditions,
    "zero_delay_is_one_common_control": True,
    "kda_cases": 2,
    "marker_cases": 2,
    "timed_kda_calls": 2 * 3 * args.calls * args.windows,
    "timed_marker_calls": 2 * 3 * args.calls * args.windows,
    "default_total_intended_sleep_ms": 4800,
    "total_intended_sleep_ms": 4800 * (args.calls / 20) * (args.windows / 2),
    "kda_geometry": {"batches": [4], "H": 32, "D": 128, "layers": 20,
                     "selected_workers": {"4": 16}},
    "marker": {"tasks": 32, "bytes_per_task": 64, "output_bytes": 2048,
               "reference_kind": 3, "reference_workers": 64, "pool_kind": 2,
               "pool_workers": [16],
               "registry": "diagnostic-private; same pool implementation, not primary pool instances",
               "callback_instrumentation": False},
    "primary_plan_sha256": hashlib.sha256(primary_plan_path.read_bytes()).hexdigest(),
    "hashes": hashes,
    "worker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "statistics": "per-window arithmetic mean(reference_A median,reference_B median)/candidate median, then GM windows",
    "confirmation_plan_sha256": hashlib.sha256(confirmation_plan_path.read_bytes()).hexdigest(),
    "confirmation_selection": confirmation_plan["selection"],
    "unused_pool8_retained_cold_setup": True,
    "scope": (
        "Fresh-process selected idle confirmation; selection comes only from the frozen pilot.  Sleep is outside KDA/dispatch timers. "
        "No large scan or AMX GEMM is used. State residency is not measured or guaranteed by the absence of scans. "
        "Tiny marker tests whether an idle-dependent dispatch penalty can occur without KDA state/arithmetic. "
        "It does not identify C-state, frequency, cache, scheduling, or wakeup as the sole hardware cause."
    ),
}
plan_path.write_text(json.dumps(plan, indent=2) + "\n")
record = {
    "complete": False, "pid": os.getpid(), "parent_pid": os.getppid(), "plan": plan,
    "pipeline_lock_expected_owner": "serialized orchestration parent, held for whole subprocess",
    "affinity_before": verify(CORES, cpus), "manual_binding": binding,
    "primary_pool_mapping": {}, "private_pool_mapping": {},
    "setup": {}, "validation": [], "rows": [],
}
def save():
    result_path.write_text(json.dumps(record, indent=2) + "\n")
def tasks():
    result = {}
    for entry in sorted(Path("/proc/self/task").glob("*"), key=lambda p: int(p.name)):
        try:
            fields = {}
            for line in (entry / "status").read_text().splitlines():
                key, sep, value = line.partition(":")
                if sep and key in ("Name", "State", "Cpus_allowed_list"):
                    fields[key] = value.strip()
            result[entry.name] = fields
        except FileNotFoundError:
            pass
    return result
def tensor_hash(value):
    assert value.is_contiguous()
    return hashlib.sha256(memoryview(value.detach().view(torch.uint8).numpy()).cast("B")).hexdigest()
save()
for workers in (8, 16):
    start = time.perf_counter_ns()
    mapping = torch.ops.kda_flow.mapping_pool(workers).tolist()
    elapsed = (time.perf_counter_ns() - start) / 1e6
    assert all(z[1] == z[2] and z[3] == 1 for z in mapping)
    assert sorted(z[2] for z in mapping) == sorted(cpus[:workers])
    record["primary_pool_mapping"][str(workers)] = mapping
    record["setup"][f"primary{workers}"] = {
        "cold_wall_ms": elapsed, "construction_ns": torch.ops.kda_flow.pool_setup_ns(workers)
    }
    start = time.perf_counter_ns()
    private_mapping = torch.ops.kda_executor_probe.prepare_pool(workers).tolist()
    elapsed = (time.perf_counter_ns() - start) / 1e6
    assert all(z[1] == z[2] and z[3] == 1 for z in private_mapping)
    assert sorted(z[2] for z in private_mapping) == sorted(cpus[:workers])
    record["private_pool_mapping"][str(workers)] = private_mapping
    record["setup"][f"private{workers}"] = {"cold_prepare_wall_ms": elapsed}
# This probe enters the same unchanged global64 team, before all timed cases.
record["omp_mapping_after_setup"] = torch.ops.kda_executor_probe.omp_mapping(CORES).tolist()
initial_tasks = tasks()
record["tasks_after_setup"] = initial_tasks
initial_masks = {tid: value["Cpus_allowed_list"] for tid, value in initial_tasks.items()}
save()
successor = torch.ones(1 << 20, dtype=torch.float32)
activation = torch.load(ROOT / "reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt", weights_only=True)

def common_add():
    torch.add(successor, 1.0, out=successor)

def sleep_control(milliseconds):
    start = time.perf_counter_ns()
    time.sleep(milliseconds / 1000.0)
    end = time.perf_counter_ns()
    return start, end

def measure(kind, geometry, arms, reset, invoke, validate):
    case_order = list(conditions)
    rng.shuffle(case_order)
    for condition in case_order:
        before = tasks()
        orders = []
        variants = {name: [] for name in arms}
        for win in range(args.windows):
            order = list(arms)
            rng.shuffle(order)
            orders.append(order)
            for name in order:
                reset()
                successor.fill_(1.0)
                usage_start = resource.getrusage(resource.RUSAGE_SELF)
                raw = []
                last = None
                for j in range(args.calls):
                    whole_start = time.perf_counter_ns()
                    sleep_start = sleep_end = None
                    if condition["order"] == "before_add":
                        sleep_start, sleep_end = sleep_control(condition["delay_ms"])
                    predecessor_start = time.perf_counter_ns()
                    common_add()
                    predecessor_end = time.perf_counter_ns()
                    if condition["order"] == "after_add":
                        sleep_start, sleep_end = sleep_control(condition["delay_ms"])
                    work_start = time.perf_counter_ns()
                    last = invoke(name, j)
                    work_end = time.perf_counter_ns()
                    common_add()
                    end = time.perf_counter_ns()
                    # Marker returned tensors are retained (no clone/probe/check inside cycle).
                    # KDA needs only final output here; every progression is validated separately.
                    raw.append((j, whole_start, predecessor_start, predecessor_end,
                                sleep_start, sleep_end, work_start, work_end, end,
                                last if kind == "bare_marker" else None))
                usage_end = resource.getrusage(resource.RUSAGE_SELF)
                validate(last, raw)
                expected = float(1 + 2 * args.calls)
                endpoints = [float(successor[0].item()), float(successor[-1].item())]
                checksum = float(torch.sum(successor).item())
                assert endpoints == [expected, expected]
                assert checksum == float(successor.numel()) * expected
                converted = []
                for entry in raw:
                    j, whole, ps, pe, ss, se, ws, we, end, marker = entry
                    actual_delay = 0.0 if ss is None else (se - ss) / 1e6
                    if condition["delay_ms"]:
                        assert actual_delay >= 0.95 * condition["delay_ms"]
                    sample = {
                        "window": win, "call": j, "layer": j % 20 if kind == "complete_KDA" else None,
                        "intended_delay_ms": condition["delay_ms"], "actual_sleep_wall_ms": actual_delay,
                        "predecessor_wall_ms": (pe - ps) / 1e6,
                        "work_outer_wall_ms": (we - ws) / 1e6,
                        "successor_wall_ms": (end - we) / 1e6,
                        "outer_call_successor_cycle_ms": (end - ws) / 1e6,
                        "whole_cycle_ms": (end - whole) / 1e6,
                    }
                    if kind == "bare_marker":
                        stats, markers = marker
                        row = stats[0].tolist()
                        assert int(row[6]) == (3 if name.startswith("reference") else 2)
                        assert int(row[7]) == 0 and row[10] == 0, "No callback profiling or fallback setup"
                        assert int(row[17]) == CORES and int(row[18]) == CORES
                        sample.update(
                            dispatch_wall_ms=row[0] / 1e6,
                            validation_wall_ms=row[8] / 1e6,
                            allocation_wall_ms=row[9] / 1e6,
                            predispatch_preparation_wall_ms=row[11] / 1e6,
                            executor_function_wall_ms=row[23] / 1e6,
                            caller_tid=int(row[12]), caller_cpu_before=int(row[13]),
                            caller_cpu_after=int(row[14]), marker_bitwise=True,
                        )
                    converted.append(sample)
                variants[name].append({
                    "window": win, "raw_samples": converted,
                    "minor_faults": usage_end.ru_minflt - usage_start.ru_minflt,
                    "major_faults": usage_end.ru_majflt - usage_start.ru_majflt,
                    "voluntary_switches": usage_end.ru_nvcsw - usage_start.ru_nvcsw,
                    "involuntary_switches": usage_end.ru_nivcsw - usage_start.ru_nivcsw,
                    "common_add_checksum": checksum, "common_add_endpoints": endpoints,
                    "correctness_checked_outside_timing": True,
                })
        after = tasks()
        for tid, mask in initial_masks.items():
            assert tid in after and after[tid]["Cpus_allowed_list"] == mask, (kind, condition["name"], tid)
        record["rows"].append({
            "kind": kind, "geometry": geometry, "condition": condition, "orders": orders,
            "variants": variants, "tasks_before": before, "tasks_after": after,
            "initial_TIDs_alive_masks_unchanged": True, "affinity_after": verify(CORES, cpus),
        })
        save()
        metric = "dispatch_wall_ms" if kind == "bare_marker" else "work_outer_wall_ms"
        print("IDLE CONTROL", kind, geometry, condition["name"], {
            name: round(statistics.median(s[metric] for w in variants[name] for s in w["raw_samples"]), 6)
            for name in arms
        }, flush=True)

batch_order = [4]
rng.shuffle(batch_order)
record["batch_order"] = batch_order
save()
for B in batch_order:
    q, k, v, g, beta = [activation[n][:B].contiguous() for n in ("q", "k", "v", "g", "beta")]
    idx = torch.arange(B, dtype=torch.int32)
    cu = torch.arange(B + 1, dtype=torch.int32)
    workers = 8 if B == 1 else 16
    torch.manual_seed(primary_plan["seed"])
    initial = torch.randn(20, B + 1, 32, 128, 128, dtype=torch.float32) * 0.01
    state = initial.clone()
    reference = initial.clone()
    def run(name, j, target):
        if name.startswith("reference"):
            return torch.ops.kda_flow.reference(
                q, k, v, g, beta, target[j % 20], idx, cu, 32, 7, 31
            )[0]
        return torch.ops.kda_flow.decode_pool(
            q, k, v, g, beta, target[j % 20], idx, cu, 128, workers, 0
        )[0]
    reference.copy_(initial)
    state.copy_(initial)
    for j in range(args.calls):
        expected = run("reference_A", j, reference)
        actual = run("pool", j, state)
        assert torch.equal(expected, actual) and torch.equal(reference[j % 20], state[j % 20]), (B, j)
    assert torch.equal(reference, state) and torch.equal(state[:, B], initial[:, B])
    expected_state = reference.clone()
    expected_output = expected.clone()
    record["validation"].append({
        "kind": "complete_KDA", "B": B, "every_output_state_transition_bitwise": True,
        "complete_ring_bitwise": True, "inactive_slot_unchanged": True,
        "expected_final_state_sha256": tensor_hash(expected_state),
        "expected_last_output_sha256": tensor_hash(expected_output),
    })
    arms = ["reference_A", "reference_B", f"pool{workers}"]
    for name in arms:
        state.copy_(initial)
        for j in range(20):
            run(name, j, state)
    def reset():
        state.copy_(initial)
    def invoke(name, j):
        return run(name, j, state)
    def validate(last, raw):
        assert torch.equal(state, expected_state) and torch.equal(last, expected_output), (B, "timed ring/output")
    measure("complete_KDA", {"B": B, "H": 32, "D": 128, "layers": 20, "selected_workers": workers},
            arms, reset, invoke, validate)
    del q, k, v, g, beta, idx, cu, initial, state, reference, expected_state, expected_output
# A fixed32-task,2KiB marker footprint removes recurrent-state arithmetic/capacity
# from this separate execution-policy control. Its registry is diagnostic-private.
expected_marker = torch.ops.kda_executor_probe.executor_profile(CORES, 32, 3)[1].clone()
marker_arms = ["reference_A", "reference_B", "private_pool16"]
def marker_invoke(name, j):
    workers = CORES if name.startswith("reference") else int(name.rsplit("pool", 1)[1])
    kind = 3 if name.startswith("reference") else 2
    return torch.ops.kda_executor_probe.executor_profile(workers, 32, kind)
for name in marker_arms:
    stats, value = marker_invoke(name, 0)
    assert torch.equal(value, expected_marker)
record["validation"].append({"kind": "bare_marker", "output_bytes": 2048,
                             "expected_marker_sha256": tensor_hash(expected_marker),
                             "all_arms_marker_bitwise": True})
def marker_validate(last, raw):
    for entry in raw:
        assert torch.equal(entry[-1][1], expected_marker), "Every returned marker must remain observable and exact"
measure("bare_marker", {"tasks": 32, "bytes_per_task": 64, "output_bytes": 2048},
        marker_arms, lambda: None, marker_invoke, marker_validate)
record["affinity_after"] = verify(CORES, cpus)
record["tasks_after"] = tasks()
record["complete"] = True
record["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
save()
print("IDLE CONDITIONING WORKER COMPLETE", str(result_path), flush=True)
