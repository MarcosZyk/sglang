"""Fixed-P64 decode controls: predecessor scan, state restoration, and pool width.

Exploratory one-process mechanism experiment. Uses the frozen primary KDA library;
does not compile, change its implementation, or change the global Torch team.
All timings include the complete existing KDA call and its common output path.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import math
import os
import random
import resource
import statistics
import time

assert Path("/.dockerenv").exists(), "Run inside the existing benchmark Docker container"
parser = argparse.ArgumentParser()
parser.add_argument("--calls", type=int, default=20)
parser.add_argument("--windows", type=int, default=2)
parser.add_argument("--rep", type=int, default=0)
args = parser.parse_args()
assert args.calls >= 20 and args.calls % 20 == 0, "Each window must traverse the entire 20-layer ring"
assert args.windows >= 1 and args.rep >= 0
ROOT = Path("/workspace")
OUT = ROOT / "reports/kda_system/flow_exploration_20261110"
# The run_flow_cache_conditioning.sh parent holds the shared pipeline flock
# for this entire subprocess and pauses/restores the standby model services.
pipeline_lock_path = ROOT / "reports/servegen_evaluation/.pipeline.lock"
primary_plan_path = OUT / "final_plan.json"
primary_plan = json.loads(primary_plan_path.read_text())
primary_paths = [
    "research/kda_system/kda_flow.cpp",
    "research/kda_system/kda_flow_pool.inc",
    "research/kda_system/kda_flow_balanced.inc",
    "research/kda_system/kda_flow_decode.inc",
    "research/kda_system/kda_flow_prefill.inc",
    "research/kda_system/balanced_affinity.py",
    ".cache/affinity_probe/probe.so",
    ".cache/torch_extensions/kda_flow/kda_flow.so",
    "reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt",
]
primary_hashes = {}
for rel in primary_paths:
    actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
    assert actual == primary_plan["hashes"][rel], ("Frozen primary hash changed", rel)
    primary_hashes[rel] = actual

from balanced_affinity import configure, verify
CORES = 64
cpus = configure(CORES)
import torch
torch.set_num_threads(CORES)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
torch.ops.load_library(str(ROOT / ".cache/torch_extensions/kda_flow/kda_flow.so"))
initial_affinity = verify(CORES, cpus)
seed = primary_plan["seed"] + 710 + args.rep
rng = random.Random(seed)
result_path = OUT / f"cache_conditioning_r{args.rep}.json"
plan_path = OUT / f"cache_conditioning_plan_r{args.rep}.json"
assert not result_path.exists() and not plan_path.exists(), "Use a new repetition; do not overwrite evidence"

def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def cache_metadata(selected):
    result = {}
    for cpu in selected:
        indexes = {}
        root = Path(f"/sys/devices/system/cpu/cpu{cpu}/cache")
        try:
            index_paths = sorted(root.glob("index*"))
        except OSError as error:
            result[str(cpu)] = {"cache_root": str(root), "indexes": {}, "error": str(error)}
            continue
        if not index_paths:
            result[str(cpu)] = {
                "cache_root": str(root), "indexes": {},
                "error": "No readable cache/index* entries exposed for this selected CPU",
            }
            continue
        for index in index_paths:
            fields = {}
            for name in ("level", "type", "size", "shared_cpu_list"):
                try:
                    fields[name] = (index / name).read_text().strip()
                except OSError as error:
                    fields[name] = {"error": str(error)}
            indexes[index.name] = fields
        result[str(cpu)] = {"cache_root": str(root), "indexes": indexes}
    return result

def process_tasks():
    """Outside timed regions; no extra parallel mapping probe is inserted in a cycle."""
    result = {}
    for task in sorted(Path("/proc/self/task").glob("*"), key=lambda p: int(p.name)):
        try:
            fields = {}
            for line in (task / "status").read_text().splitlines():
                key, sep, value = line.partition(":")
                if sep and key in ("Name", "State", "Cpus_allowed_list"):
                    fields[key] = value.strip()
            result[task.name] = fields
        except FileNotFoundError:
            pass
    return result

def tensor_hash(value):
    assert value.is_contiguous()
    raw = value.detach().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(raw).cast("B")).hexdigest()

def save():
    result_path.write_text(json.dumps(record, indent=2) + "\n")

arm_names = ["reference_A", "reference_B", "pool8", "pool16", "pool32"]
conditions = [
    {"name": "original_add4MiB", "bytes": 4 << 20, "scan": False},
    {"name": "readonly_scan512MiB", "bytes": 512 << 20, "scan": True},
    {"name": "readonly_scan2GiB", "bytes": 2 << 30, "scan": True},
]
plan = {
    "created_utc": utc_now(),
    "frozen_before_execution": True,
    "purpose": "Explain actual-model B4 reversal using controlled predecessor and read-only state restoration",
    "cores": CORES,
    "batches": [1, 4],
    "heads": 32,
    "key_dim": 128,
    "value_dim": 128,
    "state_layers": 20,
    "state_slots": "B+1; first B slots active and last slot must remain unchanged",
    "arms": arm_names,
    "base_cases": 6,
    "timed_subcases": 10,
    "conditions": conditions,
    "restoration": {
        "original_add4MiB": [False],
        "readonly_scan512MiB": [False, True],
        "readonly_scan2GiB": [False, True],
        "operation": "torch.sum(state[j%20, :B]).item(), fixed global64-team, read-only, outside KDA timer",
        "scope": "Read all active current-layer state, not inactive sentinel slot",
    },
    "calls_per_window": args.calls,
    "windows": args.windows,
    "total_kda_timed_calls": 10 * len(arm_names) * args.calls * args.windows,
    "seed": seed,
    "rep": args.rep,
    "condition_input_bytes_are": "Logical reduction input examined, not measured DRAM traffic or proven eviction",
    "primary_plan_sha256": hashlib.sha256(primary_plan_path.read_bytes()).hexdigest(),
    "primary_hashes": primary_hashes,
    "worker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "scope": (
        "One-process exploratory complete-decode KDA timings, with trained4096 activation rows selected "
        "into B1/B4 one-token shape proxies; not model latency or production payload replay. "
        "Large sums exercise fixed64 Torch reductions and are not AMX GEMM/MoE predecessors. "
        "Scan and state restoration manipulate working-set use and runtime activity together; "
        "a directional latency change alone does not identify LLC eviction or CPU-frequency cause."
    ),
}
plan_path.write_text(json.dumps(plan, indent=2) + "\n")
record = {
    "complete": False,
    "created_utc": utc_now(),
    "pid": os.getpid(),
    "pipeline_lock": {
        "path": str(pipeline_lock_path), "owner": "external run_flow_cache_conditioning.sh parent",
        "parent_pid": os.getppid(), "held_by_worker": False,
        "expected_duration": "entire benchmark subprocess",
    },
    "plan": plan,
    "affinity_before": initial_affinity,
    "cpu_cache_metadata": cache_metadata(cpus),
    "clock_cpu_scope": "time.process_time_ns: aggregate process user+system CPU across all threads",
    "pool_mapping": {},
    "pool_setup": {},
    "buffer_setup": {},
    "validation": [],
    "rows": [],
}
save()
for workers in (8, 16, 32):
    begin_wall = time.perf_counter_ns()
    begin_cpu = time.process_time_ns()
    mapping = torch.ops.kda_flow.mapping_pool(workers).tolist()
    end_cpu = time.process_time_ns()
    end_wall = time.perf_counter_ns()
    assert all(row[1] == row[2] and row[3] == 1 for row in mapping)
    assert sorted(row[2] for row in mapping) == sorted(cpus[:workers])
    record["pool_mapping"][str(workers)] = mapping
    record["pool_setup"][str(workers)] = {
        "cold_wall_ms": (end_wall - begin_wall) / 1e6,
        "cold_process_cpu_ms": (end_cpu - begin_cpu) / 1e6,
        "worker_construction_ns": torch.ops.kda_flow.pool_setup_ns(workers),
    }
record["affinity_after_pool_setup"] = verify(CORES, cpus)
record["tasks_after_pool_setup"] = process_tasks()
initial_task_masks = {
    tid: metadata["Cpus_allowed_list"] for tid, metadata in record["tasks_after_pool_setup"].items()
}
activation = torch.load(
    ROOT / "reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt",
    weights_only=True,
)
# Setup/fill is outside timing. Both large scan buffers stay allocated across all arms.
scan_buffers = {}
for condition in conditions:
    if not condition["scan"]:
        continue
    begin_wall = time.perf_counter_ns()
    begin_cpu = time.process_time_ns()
    value = torch.ones(condition["bytes"] // 4, dtype=torch.float32)
    checksum = float(torch.sum(value).item())
    end_cpu = time.process_time_ns()
    end_wall = time.perf_counter_ns()
    assert checksum == float(value.numel())
    scan_buffers[condition["name"]] = value
    record["buffer_setup"][condition["name"]] = {
        "bytes": value.numel() * value.element_size(),
        "allocation_fill_and_first_sum_wall_ms": (end_wall - begin_wall) / 1e6,
        "allocation_fill_and_first_sum_process_cpu_ms": (end_cpu - begin_cpu) / 1e6,
        "initial_checksum": checksum,
        "numel": value.numel(),
    }
successor_data = torch.ones(1 << 20, dtype=torch.float32)
record["buffer_setup"]["common_add4MiB"] = {
    "bytes": successor_data.numel() * successor_data.element_size(),
    "operation": "torch.add(successor_data, 1.0, out=successor_data)",
}
save()

def invoke(name, state, j, q, k, v, g, beta, idx, cu):
    layer = state[j % 20]
    if name.startswith("reference"):
        return torch.ops.kda_flow.reference(q, k, v, g, beta, layer, idx, cu, 32, 7, 31)[0]
    return torch.ops.kda_flow.decode_pool(
        q, k, v, g, beta, layer, idx, cu, 128, int(name[4:]), 0
    )[0]

def summarize(samples):
    names = [
        "predecessor_wall_ms", "predecessor_process_cpu_ms",
        "prewarm_wall_ms", "prewarm_process_cpu_ms",
        "kda_wall_ms", "successor_wall_ms",
        "kda_successor_cycle_ms", "whole_cycle_ms",
    ]
    summary = {name: statistics.median(sample[name] for sample in samples) for name in names}
    summary["raw_samples"] = samples
    return summary

batch_order = [1, 4]
rng.shuffle(batch_order)
record["batch_order"] = batch_order
save()
for B in batch_order:
    q, k, v, g, beta = [activation[name][:B].contiguous() for name in ("q", "k", "v", "g", "beta")]
    assert q.shape == (B, 32, 128) and k.shape == q.shape and v.shape == q.shape
    idx = torch.arange(B, dtype=torch.int32)
    cu = torch.arange(B + 1, dtype=torch.int32)
    torch.manual_seed(primary_plan["seed"])
    initial = torch.randn(20, B + 1, 32, 128, 128, dtype=torch.float32) * 0.01
    state = initial.clone()
    reference_state = initial.clone()
    candidate_state = initial.clone()
    # Verify all output and current-layer state progressions, not only the last output.
    # Non-current layers and unused state slots are covered by final complete-ring equality.
    for name in arm_names:
        reference_state.copy_(initial)
        candidate_state.copy_(initial)
        for j in range(args.calls):
            expected_output = invoke("reference_A", reference_state, j, q, k, v, g, beta, idx, cu)
            actual_output = invoke(name, candidate_state, j, q, k, v, g, beta, idx, cu)
            assert torch.equal(expected_output, actual_output), (B, name, j, "output")
            assert torch.equal(reference_state[j % 20], candidate_state[j % 20]), (B, name, j, "layer state")
        assert torch.equal(reference_state, candidate_state), (B, name, "complete ring state")
        assert torch.equal(candidate_state[:, B], initial[:, B]), (B, name, "inactive slot")
    expected_final_state = reference_state.clone()
    expected_last_output = expected_output.clone()
    # Sum checksum sequence from exact reference progression, computed outside all timed windows.
    reference_state.copy_(initial)
    expected_prewarm = []
    for j in range(args.calls):
        expected_prewarm.append(float(torch.sum(reference_state[j % 20, :B]).item()))
        invoke("reference_A", reference_state, j, q, k, v, g, beta, idx, cu)
    assert torch.equal(reference_state, expected_final_state)
    record["validation"].append({
        "B": B,
        "calls": args.calls,
        "layers": 20,
        "arms": arm_names,
        "every_output_bitwise": True,
        "every_current_layer_state_bitwise": True,
        "complete_ring_final_state_bitwise": True,
        "inactive_slot_unchanged": True,
        "expected_final_state_sha256": tensor_hash(expected_final_state),
        "expected_last_output_sha256": tensor_hash(expected_last_output),
        "expected_readonly_prewarm_checksum": expected_prewarm,
    })
    del candidate_state, reference_state
    # Warm every executor over the entire state ring before the experiment, not in a measured call.
    for name in arm_names:
        state.copy_(initial)
        for j in range(20):
            invoke(name, state, j, q, k, v, g, beta, idx, cu)
    case_order = list(conditions)
    rng.shuffle(case_order)
    save()
    for condition in case_order:
        case_start = utc_now()
        case_affinity_before = verify(CORES, cpus)
        tasks_before = process_tasks()
        levels = [False, True] if condition["scan"] else [False]
        orders = []
        samples = {(name, prewarm): [] for name in arm_names for prewarm in levels}
        windows = {(name, prewarm): [] for name in arm_names for prewarm in levels}
        checksum_receipts = []
        for window in range(args.windows):
            # Randomized adjacent cold/restored pairs share the same predecessor condition.
            paired_arms = list(arm_names)
            rng.shuffle(paired_arms)
            order = []
            for name in paired_arms:
                paired_levels = list(levels)
                rng.shuffle(paired_levels)
                order.extend((name, prewarm) for prewarm in paired_levels)
            orders.append([{"arm": name, "prewarm": prewarm} for name, prewarm in order])
            for name, prewarm in order:
                state.copy_(initial)
                successor_data.fill_(1.0)
                usage_before = resource.getrusage(resource.RUSAGE_SELF)
                raw = []
                last_output = None
                for j in range(args.calls):
                    # Keep logging, assertions, probe/mapping and checksum re-reductions
                    # out of the predecessor -> KDA -> common successor continuous cycle.
                    whole_begin = time.perf_counter_ns()
                    predecessor_cpu_begin = time.process_time_ns()
                    if condition["scan"]:
                        predecessor_checksum = float(torch.sum(scan_buffers[condition["name"]]).item())
                    else:
                        torch.add(successor_data, 1.0, out=successor_data)
                        predecessor_checksum = None
                    predecessor_cpu_end = time.process_time_ns()
                    predecessor_end = time.perf_counter_ns()
                    if prewarm:
                        prewarm_cpu_begin = time.process_time_ns()
                        prewarm_checksum = float(torch.sum(state[j % 20, :B]).item())
                        prewarm_cpu_end = time.process_time_ns()
                        prewarm_end = time.perf_counter_ns()
                    else:
                        prewarm_cpu_begin = prewarm_cpu_end = None
                        prewarm_checksum = None
                        prewarm_end = predecessor_end
                    kda_begin = time.perf_counter_ns()
                    last_output = invoke(name, state, j, q, k, v, g, beta, idx, cu)
                    kda_end = time.perf_counter_ns()
                    torch.add(successor_data, 1.0, out=successor_data)
                    cycle_end = time.perf_counter_ns()
                    raw.append((
                        j, whole_begin, predecessor_end, predecessor_cpu_begin, predecessor_cpu_end,
                        prewarm_end, prewarm_cpu_begin, prewarm_cpu_end, kda_begin, kda_end, cycle_end,
                        predecessor_checksum, prewarm_checksum,
                    ))
                usage_after = resource.getrusage(resource.RUSAGE_SELF)
                assert torch.equal(state, expected_final_state), (B, condition["name"], name, prewarm, "timed state")
                assert torch.equal(last_output, expected_last_output), (B, condition["name"], name, prewarm, "timed output")
                expected_value = float(1 + args.calls * (2 if not condition["scan"] else 1))
                endpoints = [float(successor_data[0].item()), float(successor_data[-1].item())]
                add_checksum = float(torch.sum(successor_data).item())
                assert endpoints == [expected_value, expected_value]
                assert add_checksum == float(successor_data.numel()) * expected_value
                window_samples = []
                for entry in raw:
                    (j, wb, pe, pcb, pce, pwe, pwcb, pwce, kb, ke, ce, scan_sum, prewarm_sum) = entry
                    if condition["scan"]:
                        assert scan_sum == float(scan_buffers[condition["name"]].numel())
                    if prewarm:
                        assert math.isclose(prewarm_sum, expected_prewarm[j], rel_tol=2e-6, abs_tol=1e-6)
                    sample = {
                        "window": window,
                        "call": j,
                        "layer": j % 20,
                        "predecessor_wall_ms": (pe - wb) / 1e6,
                        "predecessor_process_cpu_ms": (pce - pcb) / 1e6,
                        "predecessor_checksum": scan_sum,
                        "prewarm_wall_ms": (pwe - pe) / 1e6 if prewarm else 0.0,
                        "prewarm_process_cpu_ms": (pwce - pwcb) / 1e6 if prewarm else 0.0,
                        "prewarm_checksum": prewarm_sum,
                        "kda_wall_ms": (ke - kb) / 1e6,
                        "successor_wall_ms": (ce - ke) / 1e6,
                        "kda_successor_cycle_ms": (ce - kb) / 1e6,
                        "whole_cycle_ms": (ce - wb) / 1e6,
                    }
                    samples[(name, prewarm)].append(sample)
                    window_samples.append(sample)
                windows[(name, prewarm)].append({
                    "window": window,
                    "median_kda_wall_ms": statistics.median(s["kda_wall_ms"] for s in window_samples),
                    "median_kda_successor_cycle_ms": statistics.median(s["kda_successor_cycle_ms"] for s in window_samples),
                    "median_whole_cycle_ms": statistics.median(s["whole_cycle_ms"] for s in window_samples),
                    "minor_faults": usage_after.ru_minflt - usage_before.ru_minflt,
                    "major_faults": usage_after.ru_majflt - usage_before.ru_majflt,
                    "voluntary_context_switches": usage_after.ru_nvcsw - usage_before.ru_nvcsw,
                    "involuntary_context_switches": usage_after.ru_nivcsw - usage_before.ru_nivcsw,
                    "all_timed_final_outputs_states_bitwise": True,
                })
                checksum_receipts.append({
                    "window": window, "arm": name, "prewarm": prewarm,
                    "common_add_endpoints": endpoints,
                    "common_add_checksum": add_checksum,
                    "common_add_expected_value": expected_value,
                })
        tasks_after = process_tasks()
        for tid, mask in initial_task_masks.items():
            assert tid in tasks_after, ("Initial post-setup thread disappeared", B, condition["name"], tid)
            assert tasks_after[tid]["Cpus_allowed_list"] == mask, (
                "Initial post-setup thread affinity changed", B, condition["name"], tid, mask, tasks_after[tid]
            )
        case_affinity_after = verify(CORES, cpus)
        mappings_after = {}
        for workers in (8, 16, 32):
            mapping = torch.ops.kda_flow.mapping_pool(workers).tolist()
            assert mapping == record["pool_mapping"][str(workers)]
            mappings_after[str(workers)] = mapping
        for prewarm in levels:
            variants = {}
            for name in arm_names:
                variants[name] = summarize(samples[(name, prewarm)])
                variants[name]["windows"] = windows[(name, prewarm)]
            reference_midpoint = (
                variants["reference_A"]["kda_wall_ms"] + variants["reference_B"]["kda_wall_ms"]
            ) / 2.0
            reference_cycle_midpoint = (
                variants["reference_A"]["kda_successor_cycle_ms"] +
                variants["reference_B"]["kda_successor_cycle_ms"]
            ) / 2.0
            for name in arm_names:
                variants[name]["kda_speedup_vs_reference_AA_midpoint"] = reference_midpoint / variants[name]["kda_wall_ms"]
                variants[name]["kda_successor_speedup_vs_reference_AA_midpoint"] = (
                    reference_cycle_midpoint / variants[name]["kda_successor_cycle_ms"]
                )
            row = {
                "B": B,
                "heads": 32,
                "D": 128,
                "layers": 20,
                "state_total_bytes": initial.numel() * initial.element_size(),
                "active_current_layer_state_bytes": B * 32 * 128 * 128 * 4,
                "predecessor": condition,
                "state_prewarm": prewarm,
                "case_started_utc": case_start,
                "orders": orders,
                "variants": variants,
                "checksum_receipts": [z for z in checksum_receipts if z["prewarm"] == prewarm],
                "affinity_before": case_affinity_before,
                "affinity_after": case_affinity_after,
                "process_tasks_before": tasks_before,
                "process_tasks_after": tasks_after,
                "initial_post_setup_thread_ids_alive_and_masks_unchanged": True,
                "pool_mapping_after": mappings_after,
            }
            record["rows"].append(row)
            save()
            print(
                "CACHE CONTROL", B, condition["name"], "prewarm", prewarm,
                {name: round(z["kda_wall_ms"], 6) for name, z in variants.items()},
                "cycle",
                {name: round(z["kda_successor_cycle_ms"], 6) for name, z in variants.items()},
                flush=True,
            )
    del q, k, v, g, beta, idx, cu, initial, state, expected_final_state, expected_last_output
# Re-read the scan buffers after all cases; timed sums were also verified independently.
record["scan_buffer_final_checksums"] = {}
for name, buffer in scan_buffers.items():
    checksum = float(torch.sum(buffer).item())
    assert checksum == float(buffer.numel())
    record["scan_buffer_final_checksums"][name] = checksum
record["affinity_after"] = verify(CORES, cpus)
record["tasks_after"] = process_tasks()
record["complete"] = True
record["finished_utc"] = utc_now()
save()
print("CACHE CONDITIONING WORKER COMPLETE", str(result_path), flush=True)
