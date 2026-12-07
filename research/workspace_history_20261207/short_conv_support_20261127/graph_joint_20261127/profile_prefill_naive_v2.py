"""Interleaved-control prefill phase profile of the exact tuned GPU-flow CPU-port binary."""
from pathlib import Path
import datetime
import fcntl
import hashlib
import json
import os
import resource
import statistics
import sys
import time

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
SOURCE = Path(__file__)
REPORT = ROOT / "reports/kda_system/short_conv_support_20261127/prefill_naive_profile_20261128_v2"
SELECTED = ROOT / "reports/kda_system/gpu_parameter_tuning_20261112/SELECTED_PARAMETERS.json"
BINARY = ROOT / ".cache/torch_extensions/kda_gpu_tuned_pad_20261112/kda_gpu_tuned_pad.so"
TRACE = ROOT / "reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
LOCK = ROOT / "reports/servegen_evaluation/.pipeline.lock"
PHASES = (
    "Q normalization", "K normalization", "gate prefix",
    "diagonal coefficients", "inter coefficients + inverse",
    "large-grid recompute", "state recurrence + snapshots", "readout"
)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def workspace_bytes(total_tokens, heads, chunk, chunks):
    jobs = chunks * heads
    rows = jobs * chunk * 128
    parts = {
        "normalized_QK_BF16": 2 * total_tokens * heads * 128 * 2,
        "gate_prefix_FP32": rows * 4,
        "diagonal_FP32": jobs * chunk * 16 * 4,
        "F_and_inverse_BF16": 2 * jobs * chunk * chunk * 2,
        "U_Z_endkey_Delta_BF16": 4 * rows * 2,
        "incoming_state_snapshots_BF16": jobs * 128 * 128 * 2,
    }
    return {**parts, "total": sum(parts.values())}

def main():
    assert not REPORT.exists()
    selected = json.loads(SELECTED.read_text())
    assert selected["complete"]
    assert sha(BINARY) == selected["binary_sha256"]
    params = selected["parameters"]
    assert params == dict(chunk=64, state_tile=64, output_tile=128, dot_n=64, inverse_padding=16)
    assert not os.environ.get("LD_PRELOAD", "")
    sys.path.insert(0, str(ROOT / "research/kda_system"))
    from balanced_affinity import configure, verify
    cpus = configure(64)
    import torch
    torch.set_num_threads(64)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    torch.ops.load_library(str(BINARY))
    trace = torch.load(TRACE, weights_only=True)
    assert all(name in trace for name in ("q", "k", "v", "g", "beta"))
    assert trace["q"].shape[0] >= 4096
    heads = trace["q"].shape[1]
    assert heads == 32
    receipt = {
        "complete": False,
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "scope": "Trained A3B layer0 operand replay at actual M_B1/M_B4 prefill forward geometries; observer phases are separate from unprofiled latency.",
        "binary_sha256": sha(BINARY),
        "binary_path": str(BINARY),
        "selected_parameters_sha256": sha(SELECTED),
        "source_sha256": sha(SOURCE),
        "trace_sha256": sha(TRACE),
        "torch": torch.__version__,
        "affinity": verify(64, cpus),
        "phase_names": PHASES,
        "cases": {},
    }

    def workload(lengths, offset=0):
        indices = (torch.arange(sum(lengths)) + offset) % trace["q"].shape[0]
        x = [trace[name][indices].contiguous() for name in ("q", "k", "v", "g", "beta")]
        initial = torch.zeros(len(lengths) + 3, heads, 128, 128, dtype=torch.float32)
        state = initial.clone()
        idx = torch.arange(len(lengths), dtype=torch.int32)
        cu = torch.tensor([0] + torch.tensor(lengths).cumsum(0).tolist(), dtype=torch.int32)
        return dict(x=x, initial=initial, state=state, idx=idx, cu=cu, lengths=lengths)

    def reset(w):
        w["state"].copy_(w["initial"])

    def core(w):
        return torch.ops.kda_gpu_tuned_pad.core(
            *w["x"], w["state"], w["idx"], w["cu"],
            params["chunk"], True, True, params["state_tile"],
            params["output_tile"], params["dot_n"], params["inverse_padding"])

    def profile(w):
        return torch.ops.kda_gpu_tuned_pad.forward(
            *w["x"], w["state"], w["idx"], w["cu"],
            params["chunk"], True, True, True, params["state_tile"],
            params["output_tile"], params["dot_n"], params["inverse_padding"])

    def measure(name, w):
        reset(w)
        reference = core(w)[0].clone()
        reference_state = w["state"].clone()
        reset(w)
        observed = profile(w)
        output_equal = torch.equal(reference, observed[0])
        state_equal = torch.equal(reference_state, w["state"])
        assert output_equal and state_equal, name
        for _ in range(3):
            reset(w)
            core(w)
            reset(w)
            profile(w)
        unprofiled = []
        for window in range(3):
            row = {"A": [], "B": []}
            for trial in range(12):
                for label in (("A", "B") if (window + trial) % 2 == 0 else ("B", "A")):
                    reset(w)
                    core(w)
                    reset(w)
                    t0 = time.perf_counter_ns()
                    core(w)
                    row[label].append((time.perf_counter_ns() - t0) / 1e6)
            unprofiled.append(row)
        observed_samples = []
        for _ in range(12):
            reset(w)
            before_faults = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
            t0 = time.perf_counter_ns()
            result = profile(w)
            wall_ms = (time.perf_counter_ns() - t0) / 1e6
            minor_faults = resource.getrusage(resource.RUSAGE_SELF).ru_minflt - before_faults
            phase_ms = [float(z) * 1000 for z in result[2].tolist()]
            assert len(phase_ms) == 8
            observed_samples.append(dict(wall_ms=wall_ms, phase_ms=phase_ms,
                                         outside_phase_ms=wall_ms - sum(phase_ms),
                                         minor_faults=minor_faults))
        chunk_count = sum((length + params["chunk"] - 1) // params["chunk"] for length in w["lengths"])
        a = [statistics.median(x["A"]) for x in unprofiled]
        b = [statistics.median(x["B"]) for x in unprofiled]
        aa = [max(u / v, v / u) - 1 for u, v in zip(a, b)]
        phase_medians = [statistics.median(s["phase_ms"][i] for s in observed_samples)
                         for i in range(8)]
        return {
            "lengths": w["lengths"],
            "tokens": sum(w["lengths"]),
            "heads": heads,
            "chunks": chunk_count,
            "chunk_head_jobs": chunk_count * heads,
            "gpu_small_grid_branch": chunk_count * heads <= 256,
            "workspace_bytes_source_model": workspace_bytes(sum(w["lengths"]), heads,
                                                              params["chunk"], chunk_count),
            "validation": dict(core_vs_profile_output_bitwise=output_equal,
                               core_vs_profile_state_bitwise=state_equal),
            "unprofiled": dict(windows=unprofiled,
                               median_A_ms=statistics.median(a),
                               median_B_ms=statistics.median(b),
                               median_all_window_ms=statistics.median(a + b),
                               A_B_relative_deviation=aa),
            "observer": dict(samples=observed_samples,
                             median_wall_ms=statistics.median(s["wall_ms"] for s in observed_samples),
                             median_phase_ms=phase_medians,
                             median_phase_total_ms=statistics.median(sum(s["phase_ms"]) for s in observed_samples),
                             median_outside_phase_ms=statistics.median(s["outside_phase_ms"] for s in observed_samples)),
        }

    with LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        first = workload([1286, 1286, 1286, 238])
        reset(first)
        core(first)
        continued = first["state"][3].clone()
        b1 = workload([1286])
        second = workload([1048], offset=4096)
        second["initial"][0].copy_(continued)
        receipt["cases"]["M_B1_1286"] = measure("M_B1_1286", b1)
        receipt["cases"]["M_B4_first_4096"] = measure("M_B4_first_4096", first)
        receipt["cases"]["M_B4_append_1048"] = measure("M_B4_append_1048", second)
        receipt["complete"] = True
        receipt["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        REPORT.mkdir(parents=True)
        (REPORT / "profile.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("PREFILL_NAIVE_PROFILE_COMPLETE", json.dumps({
        case: {
            "unprofiled_ms": data["unprofiled"]["median_all_window_ms"],
            "observer_ms": data["observer"]["median_wall_ms"],
            "max_A_B_deviation": max(data["unprofiled"]["A_B_relative_deviation"]),
        }
        for case, data in receipt["cases"].items()
    }), flush=True)

if __name__ == "__main__":
    main()
