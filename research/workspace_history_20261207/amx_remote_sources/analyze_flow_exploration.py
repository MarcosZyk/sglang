#!/usr/bin/env python3
"""Analyze existing KDA flow measurements; never launch benchmark or service work.

Run from /workspace inside amx-a3b-bench. Timing comparisons use matched windows;
the output preserves failed candidates, fresh-process variation, A/A controls,
and the distinction between a complete KDA call and KDA + its ATen successor.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime
import hashlib
import heapq
import json
import math
from pathlib import Path
import statistics

DEFAULT = Path("reports/kda_system/flow_exploration_20261110")
PHASES = {
    2: "scratch_setup",
    3: "clear_normalize_alpha",
    4: "scan_state_pack_incoming_gemm",
    5: "coefficients_F_L",
    6: "solve_readout_gemm_output_conversion",
    7: "reverse_scan_delta_pack_decay_outgoing_gemm",
    8: "short_recurrence",
    9: "brgemm_release",
}


def median(values):
    return statistics.median(values) if values else None


def geomean(values):
    return math.exp(statistics.mean(math.log(v) for v in values))


def span(values):
    return [min(values), max(values)]


def read_json(path, manifest):
    data = path.read_bytes()
    manifest[path.name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    return json.loads(data)


def window_values(variant, boundary):
    if "windows" in variant:
        return [w.get(boundary + "_ms") for w in variant["windows"]]
    if boundary == "core":
        return list(variant["windows_ms"])
    return []


def arm_median(variant, boundary):
    key = "median_" + boundary + "_ms"
    if key in variant:
        return variant[key]
    return variant.get("median_ms") if boundary == "core" else None


def paired_result(row, candidate, boundary, baseline_a="baseline_A", baseline_b="baseline_B"):
    variants = row["variants"]
    a = window_values(variants[baseline_a], boundary)
    b = window_values(variants[baseline_b], boundary)
    c = window_values(variants[candidate], boundary)
    if not a or not c or all(x is None for x in c):
        return None
    assert len(a) == len(b) == len(c), "A/B/candidate windows must align"
    assert all(x is not None and x > 0 for x in a + b + c), "invalid timing"
    controls = [(x + y) / 2 for x, y in zip(a, b)]
    ratios = [x / y for x, y in zip(controls, c)]
    aa = [x / y for x, y in zip(a, b)]
    result = {
        "boundary": boundary,
        "windows": len(c),
        "baseline_paired_window_median_ms": median(controls),
        "baseline_mean_arm_medians_ms":
            (arm_median(variants[baseline_a], boundary) + arm_median(variants[baseline_b], boundary)) / 2,
        "candidate_ms": arm_median(variants[candidate], boundary),
        "paired_median_speedup": median(ratios),
        "paired_speedup_window_range": span(ratios),
        "paired_speedup_windows": ratios,
        "aa_median_ratio": median(aa),
        "aa_window_range": span(aa),
    }
    metric_names = ["minflt", "minflt_per_call", "system_cpu_ms",
                    "system_cpu_ms_per_cycle", "voluntary_switches_per_cycle",
                    "involuntary_switches_per_cycle", "cpu_ms"]
    diagnostics = {}
    for name, variant in [(baseline_a, variants[baseline_a]),
                          (baseline_b, variants[baseline_b]),
                          (candidate, variants[candidate])]:
        usages = variant.get("usage", variant.get("windows", []))
        diagnostics[name] = {metric: median([u[metric] for u in usages if metric in u])
                             for metric in metric_names if any(metric in u for u in usages)}
    result["diagnostics"] = diagnostics
    return result


def identity(row):
    case = row.get("case")
    case_name = case["name"] if isinstance(case, dict) else case
    return {
        "case": case_name or "decode_B" + str(row["B"]),
        "lengths": case.get("lengths", []) if isinstance(case, dict) else row.get("lengths", []),
        "B": row.get("B", len(case.get("lengths", [])) if isinstance(case, dict) else len(row.get("lengths", []))),
        "layers": row.get("layers", 0),
        "condition": row.get("condition", "exploratory"),
        "operator_boundary": row.get("boundary", "complete_KDA"),
        "workers": row.get("workers", row.get("selected_workers")),
        "state_allocated_bytes": row.get("state_bytes"),
        "bitwise": row.get("bitwise", row.get("bitwise_all", row.get("bitwise_equivalence"))),
    }


def analyze_campaign(paths, campaign, manifest, candidates=None):
    records, provenance = [], []
    for path in paths:
        d = read_json(path, manifest)
        assert d.get("complete"), str(path) + " incomplete"
        provenance.append({k: d[k] for k in
                           ["cores", "rep", "finished_utc", "scope", "library_sha256",
                            "source_sha256", "plan_sha256", "pool_setup",
                            "preexisting_tids_all_alive"] if k in d})
        for row in d["rows"]:
            assert identity(row)["bitwise"] is True, str(path) + " equivalence failed"
            names = candidates or [n for n in row["variants"] if n not in ["baseline_A", "baseline_B"]]
            for name in names:
                if name not in row["variants"]:
                    continue
                for boundary in ["core", "cycle"]:
                    result = paired_result(row, name, boundary)
                    if result:
                        records.append(dict(campaign=campaign, source=path.name,
                                            cores=d.get("cores", 64), rep=d.get("rep", 0),
                                            candidate=name, **identity(row), **result))
    groups = collections.defaultdict(list)
    for record in records:
        key = tuple(record[k] for k in ["campaign", "cores", "case", "layers",
                                       "condition", "candidate", "boundary"])
        groups[key].append(record)
    aggregates = []
    for key, values in sorted(groups.items()):
        ratios = [r["paired_median_speedup"] for r in values]
        aa = [r["aa_median_ratio"] for r in values]
        aggregates.append(dict(
            zip(["campaign", "cores", "case", "layers", "condition", "candidate", "boundary"], key),
            fresh_processes=len(values), reps=[r["rep"] for r in values],
            bitwise=all(r["bitwise"] for r in values),
            baseline_ms_median=median([r["baseline_mean_arm_medians_ms"] for r in values]),
            candidate_ms_median=median([r["candidate_ms"] for r in values]),
            baseline_ms_process_range=span([r["baseline_mean_arm_medians_ms"] for r in values]),
            candidate_ms_process_range=span([r["candidate_ms"] for r in values]),
            speedup_geomean=geomean(ratios), speedup_process_range=span(ratios),
            aa_geomean=geomean(aa), aa_process_range=span(aa),
            process_results=values))
    return {"records": records, "aggregates": aggregates, "provenance": provenance}


def analyze_profiles(d):
    result = []
    for row in d["rows"]:
        samples = []
        for p in row["profiles"]:
            callbacks = [c for c in p["all_callbacks"] if c[15]]
            total = sum(c[0] for c in callbacks)
            samples.append({
                "wall_ms": p["wall_ms"],
                "cpp_call_ms": p["caller"][0] / 1e6,
                "output_allocate_init_ms": p["caller"][1] / 1e6,
                "parallel_span_ms": p["caller"][2] / 1e6,
                "worker_time_ms": total / 1e6,
                "callback_count": p["callback_count"],
                "min_callback_ms": p["min_callback_ns"] / 1e6,
                "max_callback_ms": p["max_callback_ns"] / 1e6,
                "max_min_callback_ratio": p["max_callback_ns"] / p["min_callback_ns"],
                "worker_phase_percent":
                    {name: 100 * sum(c[index] for c in callbacks) / total
                     for index, name in PHASES.items()},
            })
        result.append({
            **identity(row), "samples": samples,
            "median": {key: median([s[key] for s in samples])
                       for key in samples[0] if key != "worker_phase_percent"},
            "median_worker_phase_percent":
                {name: median([s["worker_phase_percent"][name] for s in samples])
                 for name in PHASES.values()},
            "accounted_phase_worker_ms_medians":
                {name: median([sum(c[index] for c in p["all_callbacks"] if c[15]) / 1e6
                               for p in row["profiles"]])
                 for index, name in PHASES.items()},
        })
    return result



def analyze_executor(d):
    assert d["complete"]
    rows = []
    for row in d["rows"]:
        assert row["bitwise_markers"]
        variants = {}
        for kind, variant in row["variants"].items():
            v = {key: variant[key] for key in
                 ["median_wall_ms", "median_cycle_ms", "median_dispatch_ms"]}
            v["dispatch_windows_ms"] = [w["dispatch_ms"] for w in variant["windows"]]
            v["observer"] = "profiled" if int(kind) < 2 else "unprofiled"
            v["executor"] = "independent_pool" if int(kind) % 2 == 0 else "explicit_OpenMP"
            if int(kind) < 2:
                last = [w["last_profile"] for w in variant["windows"]]
                v["max_worker_span_ms_median"] = median([p[0][3] / 1e6 for p in last])
                v["summed_worker_cpu_ms_median"] = median([p[0][2] / 1e6 for p in last])
                v["active_workers_median"] = median([sum(worker[5] > 0 for worker in p[1:]) for p in last])
                v["profiled_last_samples"] = [
                    {"dispatch_ms": p[0][0] / 1e6,
                     "summed_callback_wall_ms": p[0][1] / 1e6,
                     "summed_callback_cpu_ms": p[0][2] / 1e6,
                     "max_worker_span_ms": p[0][3] / 1e6,
                     "callbacks": p[0][19]}
                    for p in last]
            variants[kind] = v
        rows.append({"workers": row["workers"], "tasks": row["tasks"],
                     "bitwise_markers": True, "variants": variants})
    traces = []
    for trace in d["actual_kda_traces"]:
        preserved = trace["omp_mapping_before"] == trace["omp_mapping_after"]
        assert preserved == trace["team_mapping_preserved"]
        traces.append({
            "B": trace["B"], "workers": trace["workers"],
            "OMP_team_size_before": len(trace["omp_mapping_before"]),
            "team_tids_preserved": trace["team_tids_preserved"],
            "team_mapping_preserved": preserved,
            "all_before_tids_preserved_after_kda":
                set(trace["task_ids_before"]).issubset(trace["task_ids_after_kda"]),
            "all_before_tids_preserved_after_successor":
                set(trace["task_ids_before"]).issubset(trace["task_ids_after_successor"]),
            "OMP_mapping_before": trace["omp_mapping_before"],
            "OMP_mapping_after": trace["omp_mapping_after"],
        })
    return {"scope": d["scope"], "source_sha256": d["source_sha256"],
            "primary_sha256": d["primary_sha256"], "rows": rows,
            "actual_kda_traces": traces}


def scheduling_model():
    lengths, heads, chunk = [326, 624, 1286, 2908], 32, 32
    weights = [math.ceil(n / chunk) for n in lengths for _ in range(heads)]
    model = []
    for workers in [32, 48, 64, 80, 96]:
        # Same contiguous ceil(N/P) task partition used by the ATen parallel loop.
        step = math.ceil(len(weights) / workers)
        static_loads = [sum(weights[i:i+step]) for i in range(0, len(weights), step)]
        heap = [(0, i) for i in range(workers)]
        heapq.heapify(heap)
        for weight in sorted(weights, reverse=True):
            load, owner = heapq.heappop(heap)
            heapq.heappush(heap, (load + weight, owner))
        lower = max(max(weights), math.ceil(sum(weights) / workers))
        model.append({"workers": workers, "static_max_chunks": max(static_loads),
                      "lpt_max_chunks": max(x[0] for x in heap),
                      "conditional_lower_bound_chunks": lower,
                      "static_to_lpt_max_load_ratio": max(static_loads) / max(x[0] for x in heap)})
    return {"lengths": lengths, "heads": heads, "chunk": chunk,
            "weights_per_sequence_head": [math.ceil(n/chunk) for n in lengths],
            "total_weight": sum(weights), "rows": model,
            "assumptions": "Independent unsplit whole-head jobs with time proportional to chunk count; "
                           "same execution cost per chunk and no scheduling/cache/dispatch overhead. "
                           "Conditional makespan bound, not proof whole KDA is theoretically optimal."}


def service_receipts(root, manifest):
    result = {}
    for prefix in ["final", "pool_sweep", "pool_confirm", "executor_profile"]:
        paths = [root / (prefix + "_services_" + suffix + ".json")
                 for suffix in ["before", "restored"]]
        if not all(p.exists() for p in paths):
            result[prefix] = {"receipt_pair_present": False}
            continue
        before, after = [read_json(p, manifest) for p in paths]
        before = {c["name"]: c for c in before}
        after = {c["name"]: c for c in after}
        result[prefix] = {"receipt_pair_present": True, "containers": []}
        for name in before:
            b, a = before[name], after[name]
            same = (b["cpus"] == a["cpus"]
                    and b["state"]["Running"] == a["state"]["Running"]
                    and b["state"]["Paused"] == a["state"]["Paused"])
            result[prefix]["containers"].append(
                {"name": name, "cpus": a["cpus"], "running": a["state"]["Running"],
                 "paused": a["state"]["Paused"], "same_running_paused_cpuset": same})
    return result


def table(rows, columns):
    return "\n".join(["| " + " | ".join(label for label, _ in columns) + " |",
                       "| " + " | ".join("---" for _ in columns) + " |"]
                      + ["| " + " | ".join(str(fn(r)) for _, fn in columns) + " |" for r in rows])


def summary_table(rows, label=lambda r:r["case"]):
    return table(rows, [
        ("Case", label),
        ("Baseline (ms)", lambda r:f'{r["baseline_ms_median"]:.4f}'),
        ("Candidate (ms)", lambda r:f'{r["candidate_ms_median"]:.4f}'),
        ("Speedup", lambda r:f'{r["speedup_geomean"]:.3f}x'),
        ("Fresh-process range", lambda r:f'{r["speedup_process_range"][0]:.3f}–{r["speedup_process_range"][1]:.3f}x'),
        ("A/A range", lambda r:f'{r["aa_process_range"][0]:.3f}–{r["aa_process_range"][1]:.3f}'),
    ])


def report(d):
    final = d["campaigns"]["final"]["aggregates"]
    sweep = d["campaigns"]["pool_sweep"]["aggregates"]
    confirm = d["campaigns"]["pool_confirm"]["aggregates"]
    transition = d["campaigns"]["direct_omp_transition"]["aggregates"]
    window = d["campaigns"]["window_pilot"]["aggregates"]
    cold_setup = []
    for workers in ["8", "16", "32"]:
        values = [p["pool_setup"][workers]["cold_setup_wall_ms"]
                  for p in d["campaigns"]["final"]["provenance"] if p["cores"] == 64]
        cold_setup.append({"workers": workers, "median_ms": median(values), "range_ms": span(values)})
    case_order = {c["name"]: i for i, c in enumerate(d["plans_and_validation"]["final_plan.json"]["prefill_cases"])}
    prefill64 = sorted([r for r in final if r["cores"] == 64 and r["candidate"] == "balanced"],
                       key=lambda r:case_order[r["case"]])
    ragged = [r for r in final if r["candidate"] == "balanced" and r["case"] == "M_B4_ragged"]
    decode20 = [r for r in final if r["cores"] == 64 and r["layers"] == 20
                and r["condition"] == "torch_transition"]
    profiles = [p for p in d["profiles"] if not p["case"].startswith("decode")]
    failed20 = [r for r in transition if r["layers"] == 20 and r["condition"] == "full_team_transition"
                and r["candidate"] == "selected" and r["boundary"] == "cycle"]
    warm20 = [r for r in transition if r["layers"] == 20 and r["condition"] == "warm"
              and r["candidate"] == "selected"]
    selected_windows = [r for r in window if r["candidate"] in
                        ["window8_rows128_raw", "window32_rows64_raw"] and
                        r["case"] in ["prefill_L326", "prefill_L1286", "prefill_L6843",
                                     "prefill_B8_equal", "prefill_B4_ragged"]]
    # Preserve all pilot results in ANALYSIS/results even if case labels differ.
    if not selected_windows:
        selected_windows = [r for r in window if r["candidate"] in
                            ["window8_rows128_raw", "window32_rows64_raw"]]
    parts = [
        "# KDA execution-flow exploration: measured design decisions",
        "",
        "The final operator confirmation is complete: 15/15 configurations "
        "(five core allocations × three fresh processes). The independent decode pool sweep "
        "and its held-out B2/B3 confirmation each completed 3/3 fresh processes. "
        "Weighted whole-head scheduling gives a repeatable gain for ragged prefill; "
        "an independent persistent executor improves small-batch decode without the severe "
        "ATen successor penalty of directly shrinking its shared OpenMP team. "
        "Uniform prefill and large-batch decode retain the reference path in the proposed dispatch.",
        "",
        "## Scope and comparison method",
        "",
        "These are complete-KDA operator replays using trained 4096-token Q/K/V/g/beta rows "
        "repeated to ServeGen-selected sequence geometries. They establish execution and operator "
        "effects; they do not measure native production payloads, complete models, TTFT, or serving SLOs. "
        "All final comparison arms share the correctness, focused-workspace, live-padding, "
        "and fresh-output repairs. Those common repairs are not credited to the new scheduling/executor designs.",
        "",
        "Each window uses (baseline_A + baseline_B)/2 divided by the candidate. "
        "We take the median of those paired ratios within each fresh process, then their geometric mean "
        "across fresh processes. Ranges show those fresh-process medians, not confidence intervals. "
        "Absolute latencies are the median across processes of the mean of the two baseline arm medians "
        "and of the candidate median. Therefore the displayed speedup need not equal the ratio of displayed "
        "latency medians. A/A controls use matched baseline_A/baseline_B windows. "
        "Seven randomized-order windows are retained per process.",
        "",
        "## Prefill: preserve causal ownership, repair workload imbalance",
        "",
        "The recurrence across chunks within a head is causal. Heads and requests are independent; "
        "preparing token/chunk-local coefficients does not depend on the incoming state. "
        "The confirmed redesign changes only the assignment of whole-head jobs, preserving their "
        "existing AMX computation, recurrence order, per-head scratch, and output math bit for bit.",
        "",
        summary_table(prefill64),
        "",
        "Unconditional LPT assignment adds overhead for uniform/B1 cases. "
        "The measured positive case is ragged B4 with lengths [326,624,1286,2908]. "
        "Equal B4 and ragged B4 both contain 5144 tokens, making their profile comparison informative "
        "about scheduling rather than aggregate work.",
        "",
        table(profiles, [
            ("Case", lambda r:r["case"]),
            ("Callbacks", lambda r:int(r["median"]["callback_count"])),
            ("Minimum callback (ms)", lambda r:f'{r["median"]["min_callback_ms"]:.3f}'),
            ("Maximum callback (ms)", lambda r:f'{r["median"]["max_callback_ms"]:.3f}'),
            ("Output alloc/init (ms)", lambda r:f'{r["median"]["output_allocate_init_ms"]:.3f}'),
            ("Summed worker time (ms)", lambda r:f'{r["median"]["worker_time_ms"]:.1f}'),
        ]),
        "",
        "Ragged worker imbalance is directly visible in callback time. B1 has only 32 head callbacks "
        "on 64 cores: increasing available cores cannot create more independent whole-head jobs. "
        "The next B1 design must expose finer work while respecting the state recurrence and its added traffic.",
        "",
        "### Worker-time composition",
        "",
        table(profiles, [
            ("Case", lambda r:r["case"]),
            ("Norm/clear", lambda r:f'{r["median_worker_phase_percent"]["clear_normalize_alpha"]:.1f}%'),
            ("Incoming group", lambda r:f'{r["median_worker_phase_percent"]["scan_state_pack_incoming_gemm"]:.1f}%'),
            ("F/L", lambda r:f'{r["median_worker_phase_percent"]["coefficients_F_L"]:.1f}%'),
            ("Solve/readout", lambda r:f'{r["median_worker_phase_percent"]["solve_readout_gemm_output_conversion"]:.1f}%'),
            ("Outgoing group", lambda r:f'{r["median_worker_phase_percent"]["reverse_scan_delta_pack_decay_outgoing_gemm"]:.1f}%'),
        ]),
        "",
        "These percentages divide summed instrumented callback phase times by summed callback totals. "
        "They are worker-time composition, not critical-path wall fractions. Incoming and outgoing groups "
        "include scans, packing, and GEMM; this instrumentation cannot attribute their time to packing or "
        "GEMM alone. Python wall time and C++ caller timing have different boundaries, so component medians "
        "are not forced to sum to the Python wall latency.",
        "",
        "### Conditional scheduling model and core scaling",
        "",
        "For chunk size 32 and 32 heads, the four sequence-head weights are "
        "[11,20,41,91], each repeated 32 times, totaling 5216 chunks. Under an unsplit "
        "whole-head proportional-cost model the makespan lower bound is "
        "max(max_head_weight, ceil(total_weight/P)).",
        "",
        table(d["scheduling_model"]["rows"], [
            ("Cores", lambda r:r["workers"]),
            ("Static maximum", lambda r:r["static_max_chunks"]),
            ("LPT maximum", lambda r:r["lpt_max_chunks"]),
            ("Conditional lower bound", lambda r:r["conditional_lower_bound_chunks"]),
        ]),
        "",
        summary_table(ragged, lambda r:str(r["cores"]) + " cores"),
        "",
        "At 64–96 workers LPT reaches the conditional 91-chunk bound. The longest head remains indivisible, "
        "explaining why this scheduling model predicts no additional benefit from more workers. "
        "The bound excludes dispatch, memory hierarchy, and chunk cost differences and does not prove "
        "that the whole operator or its AMX microkernel is theoretically optimal.",
        "",
        "## Rejected prefill redesign: parallel preparation windows",
        "",
        "The implemented candidate prepares finite windows in independent (sequence,head,chunk) jobs, "
        "then executes the causal recurrence in (sequence,head,value-row) jobs. It exposes concurrency "
        "but adds two parallel barriers per window, a materialized intermediate, and smaller GEMMs. "
        "Prepared bytes per chunk/head are 6CD + 6C² + 4D = 31,232 bytes for C=32,D=128. "
        "With W=32 this is 30.5 MiB for B1/H32, 122 MiB for B4, and 244 MiB for B8.",
        "",
        summary_table(selected_windows, lambda r:r["case"] + " / " + r["candidate"]),
        "",
        "These are single-process exploratory results; all raw controls and negative cases are retained. "
        "Removing prepared-buffer initialization helps some cases but does not make the window design "
        "competitive. Zero-minor-fault regressions show paging is not the sole cause. "
        "Window size changes capacity, barriers, task supply, and GEMM geometry simultaneously. "
        "The 48 KiB L1D and 2 MiB per-core L2 capacities motivate resident-window controls; they do not "
        "constitute a measured cache-miss explanation. A fair future control separates fresh/resident "
        "allocation from caller-clear/producer-write and profiles prepare, recurrence, and release.",
        "",
        "## Decode: optimize the executor as well as the fixed-state recurrence",
        "",
        "A one-token decode cannot parallelize time. Requests, heads, and value rows are independent "
        "work dimensions. Its FP32 recurrent math is small; dispatch, wakeup, state traffic, and "
        "interaction with surrounding ATen work can dominate. AMX GEMM peak throughput alone "
        "does not choose a good executor for this GEMV/rank-one update regime.",
        "",
        "### Why directly shrinking OpenMP is rejected",
        "",
        "Direct small-team OpenMP looks fast in warm isolation but changes a runtime also used by "
        "Torch and SGLang CPU kernels. The controlled sequence runs an actual full-team Torch add "
        "before every KDA call and separately clocks the contiguous KDA + Torch-add successor cycle.",
        "",
        summary_table(warm20, lambda r:r["case"] + " / warm core"),
        "",
        summary_table(failed20, lambda r:r["case"] + " / successor cycle"),
        "",
        table(d["omp_thread_lifecycle"]["rows"], [
            ("Snapshot", lambda r:r["rep"]),
            ("Threads before", lambda r:r["before_count"]),
            ("After small team", lambda r:r["after_short_count"]),
            ("After full team", lambda r:r["after_full_count"]),
            ("Retired", lambda r:r["retired_count"]),
            ("Created", lambda r:r["created_count"]),
        ]),
        "",
        "The lifecycle snapshots wait 20 ms for exits and are not latency measurements. "
        "They confirm worker retirement/recreation for the controlled 64→8→64 transition. "
        "Runtime-linkage inspection maps one Torch-bundled libgomp and the same GOMP_parallel symbol "
        "across loaded handles; standalone ldd resolution does not establish two active runtimes. "
        "This evidence explains the rejected transition design, not a complete-model regression.",
        "",
        "### Persistent independent executor: final confirmation",
        "",
        "The candidate keeps a separate pinned worker pool with static work ranges and leaves the "
        "shared ATen OpenMP allocation intact. Work is invoked synchronously and workers remain resident "
        "between calls. FP32 recurrence, fresh output, indexed-state ownership, and output values "
        "remain bitwise identical. Pool construction is measured separately as a cold, one-time boundary.",
        "",
        summary_table(decode20, lambda r:r["case"] + " / " + r["boundary"]),
        "",
        table(cold_setup, [
            ("Pool workers", lambda r:r["workers"]),
            ("Cold setup median (ms)", lambda r:f'{r["median_ms"]:.3f}'),
            ("Fresh-process range (ms)", lambda r:f'{r["range_ms"][0]:.3f}–{r["range_ms"][1]:.3f}'),
        ]),
        "",
        "The B8 32-worker pool is a negative result and is excluded from the proposed dispatch. "
        "A pool is not universally faster: reduced executor overhead competes with available memory "
        "bandwidth, state working set, and work assigned per worker.",
        "",

        "### Dispatch-size control and runtime preservation",
        "",
        "A diagnostic marker workload keeps the same 32 independent tasks and bitwise-identical "
        "outputs while varying the pool from 8 to 32 to 64 workers. Allocation, validation, and "
        "identity setup are outside the dispatch boundary; job publication, callback construction, "
        "wakeup, completion synchronization, and task execution remain inside it.",
        "",
        table([r for r in d["executor_profile"]["rows"] if r["tasks"] == 32], [
            ("Pool workers", lambda r:r["workers"]),
            ("Unprofiled dispatch (us)", lambda r:f'{r["variants"]["2"]["median_dispatch_ms"]*1000:.2f}'),
            ("Profiled max worker span (us)", lambda r:f'{r["variants"]["0"]["max_worker_span_ms_median"]*1000:.2f}'),
            ("Active workers", lambda r:int(r["variants"]["0"]["active_workers_median"])),
        ]),
        "",
        "The same task count takes longer to dispatch as workers increase, even though the longest "
        "instrumented worker computation span decreases. Pool64 wakes 64 workers for only 32 active "
        "task owners. This isolates executor-size overhead from KDA math and output changes. "
        "The profiled span includes tracing overhead; unprofiled dispatch and profiled compute span "
        "are separate observations and must not be subtracted to estimate a mutex or OS-wakeup fraction. "
        "Summed worker CPU time is not a wall-time component.",
        "",
        table(d["executor_profile"]["actual_kda_traces"], [
            ("Actual KDA batch", lambda r:r["B"]),
            ("KDA executor", lambda r:"reference" if r["workers"] is None else "pool" + str(r["workers"])),
            ("OMP team size", lambda r:r["OMP_team_size_before"]),
            ("Team TIDs preserved", lambda r:r["team_tids_preserved"]),
            ("CPU/mask mapping preserved", lambda r:r["team_mapping_preserved"]),
        ]),
        "",
        "These outside-timed-loop traces invoke the primary KDA implementation and verify that "
        "the surrounding 64-thread ATen team retains its thread IDs and CPU/mask mapping. "
        "They complement the isolated diagnostic pool experiment.",
        "",
        "### Executor sweep and held-out confirmation",
        "",
        summary_table([r for r in sweep if r["boundary"] == "cycle"],
                      lambda r:r["case"] + " / " + r["candidate"]),
        "",
        "The sweep selects pool8 for B1/B2/B3 and pool16 for B4 at 64 allocated cores; "
        "other batches use the common-repair reference path. B2/B3 are confirmed in three new "
        "processes with a separate seed and a plan frozen before confirmation.",
        "",
        summary_table(confirm, lambda r:r["case"] + " / " + r["boundary"]),
        "",
        "Every pool sweep/confirmation process retained all pre-existing thread IDs after measurement. "
        "This tests runtime preservation in these processes. It does not replace a real model-boundary "
        "measurement: end-to-end integration and actual successor operators remain a separate validation.",
        "",
        "## Validation, provenance, and next decisions",
        "",
        "All final confirmation timing rows are bitwise equivalent. Six focused correctness cases "
        "also verify FP32 state/output equivalence, noncompact strides, indexed-state ownership, and "
        "concurrent calls, including mixed [17,33,16,0] and short [1,3,16,0] sequences.",
        "",
        "Preserve the current streaming AMX recurrence for uniform prefill; use weighted whole-head "
        "placement where chunk-count imbalance is real. Retain the reference decode executor for "
        "unsupported or large batches; apply the independently confirmed pool policy to small decode "
        "batches and measure it around actual model operators. Further prefill work should isolate "
        "normalization/scan, packing, solve, and GEMM time before expanding intermediates or splitting "
        "the state owner. The existing outgoing optimization alone cannot establish an operator gain "
        "when the rest of execution and runtime interactions dominate.",
        "",
        "ANALYSIS.json contains complete per-process/window ratios, phase records, cold pool setup, "
        "source/library hashes, plans, validation, and service-restoration receipts. results.csv contains "
        "one row per candidate/boundary/fresh process, including failed designs. "
        "Receipts compare paused/running/cpuset states; they do not claim HTTP service health.",
        "",
    ]
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    root, out = args.input_dir, args.output_dir or args.input_dir
    manifest = {}
    plans = {name: read_json(root / name, manifest) for name in
             ["final_plan.json", "pool_confirm_plan.json", "final_validation.json"]}
    statuses = {name: read_json(root / name, manifest) for name in
                ["final_status.json", "pool_sweep_status.json", "pool_confirm_status.json"]}
    assert all(s["complete"] for s in statuses.values())
    assert len(statuses["final_status.json"]["finished"]) == 15
    assert plans["final_plan.json"]["frozen_before_confirmation"]
    assert plans["pool_confirm_plan.json"]["frozen_before_confirmation"]
    paths = [root / f"final_c{cores}_r{rep}.json" for cores, rep in plans["final_plan.json"]["configs"]]
    campaigns = {
        "final": analyze_campaign(paths, "final", manifest),
        "pool_sweep": analyze_campaign([root / f"pool_sweep_r{r}.json" for r in range(3)],
                                      "pool_sweep", manifest),
        "pool_confirm": analyze_campaign([root / f"pool_confirm_r{r}.json" for r in range(3)],
                                        "pool_confirm", manifest),
        "direct_omp_transition":
            analyze_campaign([root / "transition_probe_c64_r0.json"], "direct_omp_transition", manifest),
        "window_pilot":
            analyze_campaign([root / "pilot_v2_c64_r0.json"], "window_pilot", manifest,
                             [n for n in json.loads((root / "pilot_v2_c64_r0.json").read_text())["rows"][0]["variants"]
                              if n.startswith("window")]),
    }
    profile = read_json(root / "profile_c64_r0.json", manifest)
    lifecycle = read_json(root / "omp_thread_lifecycle.json", manifest)
    executor = read_json(root / "executor_profile.json", manifest)
    executor_build = read_json(root / "executor_probe_build.json", manifest)
    life_rows = []
    for rep, r in enumerate(lifecycle["rows"]):
        retired = set(r["before"]) - set(r["after_short"])
        created = set(r["after_full"]) - set(r["after_short"])
        assert retired == set(r["retired_in_short"]) and created == set(r["new_in_full"])
        life_rows.append(dict(rep=rep, before_count=len(r["before"]),
                              after_short_count=len(r["after_short"]),
                              after_full_count=len(r["after_full"]),
                              retired_count=len(retired), created_count=len(created)))
    validation = plans["final_validation.json"]
    assert validation["complete"] and len(validation["rows"]) == 6
    assert all(all(row[k] for k in ["bitwise32", "noncompact_strides", "ownership", "concurrent_calls"])
               for row in validation["rows"])
    self_path = Path(__file__)
    analysis = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "analysis_script_sha256": hashlib.sha256(self_path.read_bytes()).hexdigest(),
        "measurement_scope": "Complete-operator controlled replay, not native payload/model/E2E timing",
        "ratio_formula": "median_window(((baseline_A + baseline_B)/2)/candidate); "
                         "geomean of those medians across fresh processes",
        "campaigns": campaigns,
        "profiles": analyze_profiles(profile),
        "executor_profile": analyze_executor(executor),
        "executor_probe_build": executor_build,
        "scheduling_model": scheduling_model(),
        "omp_thread_lifecycle": {"scope": lifecycle["scope"], "rows": life_rows},
        "plans_and_validation": plans,
        "statuses": statuses,
        "service_receipts": service_receipts(root, manifest),
        "input_manifest": manifest,
        "proposed_dispatch": {
            "prefill": "Reference for uniform weights or no whole-head imbalance; "
                       "LPT for measured ragged whole-head imbalance. Structural dispatch not timed here.",
            "decode_64core_append1": {"pool8": [1, 2, 3], "pool16": [4],
                                    "reference_for_other_batches": True},
            "status": "Proposed policy, independent confirmation at operator boundary; model/E2E separate",
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "ANALYSIS.json").write_text(json.dumps(analysis, indent=2) + "\n")
    fields = ["campaign", "source", "cores", "rep", "case", "B", "layers", "condition",
              "candidate", "workers", "boundary", "bitwise", "windows",
              "baseline_mean_arm_medians_ms", "baseline_paired_window_median_ms",
              "candidate_ms", "paired_median_speedup", "aa_median_ratio"]
    with (out / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for campaign in campaigns.values():
            writer.writerows(campaign["records"])
    (out / "REPORT.md").write_text(report(analysis))
    print(json.dumps({"written": [str(out / name) for name in ["ANALYSIS.json", "results.csv", "REPORT.md"]],
                      "records": sum(len(c["records"]) for c in campaigns.values()),
                      "final_configs": len(paths),
                      "all_final_bitwise": all(r["bitwise"] for r in campaigns["final"]["records"])}))


if __name__ == "__main__":
    main()
