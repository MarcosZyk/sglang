"""Matched complete Kimi-K3 decoder layer0, final KDA versus tuned GPU-flow CPU port."""
from pathlib import Path
import argparse, datetime, hashlib, json, math, os, random, statistics, sys, time
assert Path("/.dockerenv").exists()
assert not os.environ.get("LD_PRELOAD", "")
ROOT = Path("/workspace")
SYS = ROOT / "research/kda_system"
sys.path.insert(0, str(SYS))
from balanced_affinity import configure, verify

parser = argparse.ArgumentParser()
parser.add_argument("--rep", type=int, required=True)
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()
cores = 64
cpus = configure(cores)
import torch
torch.set_num_threads(cores)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
from complete_layer_impl import DenseLayer, weights, error, H, D, REPORT
affinity = verify(cores, cpus)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

tuned_receipt = json.loads((REPORT / "gpu_parameter_tuning_20261112/SELECTED_PARAMETERS.json").read_text())
params = tuned_receipt["parameters"]
port_binary = ROOT / ".cache/torch_extensions/kda_gpu_tuned_pad_20261112/kda_gpu_tuned_pad.so"
final_binary = ROOT / ".cache/torch_extensions/kda_cache_20261111/kda_cache.so"
assert sha(port_binary) == tuned_receipt["binary_sha256"]
assert sha(final_binary) == "e2e8ee20ca64c0fc09f5bd1015ecaaf4ec628524fbf61529f513427e4cc31bee"
torch.ops.load_library(str(port_binary))
torch.ops.load_library(str(final_binary))
model = DenseLayer(weights())
validation = json.loads((REPORT / "complete_layer/validation.json").read_text())
assert validation["complete"]
names = {"chat_square", "large_observation", "ragged_batch", "replayed_decode_b4"}
records = [r for r in validation["rows"] if r["name"] in names]
if args.smoke:
    records = records[:1]
outdir = REPORT / "serving_layer_ablation_20261126/k3_layer"
outdir.mkdir(parents=True, exist_ok=True)
output = outdir / (f"smoke_r{args.rep}.json" if args.smoke else f"worker_r{args.rep}.json")
assert not output.exists()
rows = []
result = {
    "complete": False, "rep": args.rep, "cores": cores,
    "model": "moonshotai/Kimi-K3", "revision": "f831ab66814297da540d832a5235f8e904f29d06",
    "layer": 0, "affinity": affinity, "rows": rows,
    "binaries": {"tuned_gpu_flow_cpu_port": sha(port_binary), "final_amx": sha(final_binary)},
    "source_sha256": sha(__file__),
    "scope": "One trained dense decoder layer0 using preserved K3 image-derived hidden inputs and independent FP64 recurrence oracle. The complete layer includes projections, convolution, KDA, output gate/projection, attention residual, normalization and dense MLP. No full K3 inference.",
}
def save():
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2) + "\n")
    temp.replace(output)
save()
rng = random.Random(20261126 + args.rep)

for rec in records:
    source = ROOT / rec["path"]
    assert sha(source) == rec["sha256"]
    x = torch.load(source, weights_only=True)
    batch = len(x["indices"])
    pool = torch.zeros(batch + 1, H, D, D)
    initial = x["initial_state"]
    is_decode = rec["name"] == "replayed_decode_b4"
    positive = [n for n in rec["lengths"] if n > 0]
    balanced = bool(not is_decode and batch * H > cores and max(positive) >= 2 * min(positive))
    final_op = torch.ops.kda_cache.balanced if balanced else torch.ops.kda_cache.reference
    def reset():
        pool[:batch].copy_(initial)
        pool[batch:].zero_()
    def execute(variant):
        t0 = time.perf_counter_ns()
        (q, k, v, g, beta, gate), conv = model.prepare(x["hidden"], x["cu"], x["initial_conv"])
        t1 = time.perf_counter_ns()
        if variant == "port":
            y, state = torch.ops.kda_gpu_tuned_pad.core(
                q, k, v, g, beta, pool, x["indices"], x["cu"],
                params["chunk"], True, not is_decode, params["state_tile"],
                params["output_tile"], params["dot_n"], params["inverse_padding"])
        else:
            y, state = final_op(q, k, v, g, beta, pool, x["indices"], x["cu"],
                                32, 2 if is_decode else 7, 447)
        t2 = time.perf_counter_ns()
        layer_out, block = model.finish(x["hidden"], y, gate)
        t3 = time.perf_counter_ns()
        assert state.data_ptr() == pool.data_ptr()
        metrics = {
            "layer_ms": (t3-t0)/1e6,
            "prepare_ms": (t1-t0)/1e6,
            "core_ms": (t2-t1)/1e6,
            "finish_ms": (t3-t2)/1e6,
        }
        return layer_out, block, metrics

    checks = {}
    for variant in ("port", "final"):
        reset()
        with torch.inference_mode():
            layer_out, block, _ = execute(variant)
        ck = {
            "output": error(layer_out, x["output"]),
            "state": error(pool[:batch], x["state"]),
            "block": error(block, x["block"]),
            "untouched": bool(pool[batch:].count_nonzero() == 0),
        }
        assert ck["untouched"] and all(z["finite"] and z["normalized_rms"] < .02 for z in ck.values() if isinstance(z, dict)), (rec["name"], variant, ck)
        checks[variant] = ck
    arms = ["port_A", "port_B", "final_A", "final_B"]
    for arm in arms:
        reset()
        with torch.inference_mode():
            execute("port" if arm.startswith("port") else "final")
    windows = 1 if args.smoke else 7
    trials = 1 if args.smoke else 2
    observations = {arm: [] for arm in arms}
    orders = []
    for window in range(windows):
        local = {arm: [] for arm in arms}
        for trial in range(trials):
            order = arms.copy()
            rng.shuffle(order)
            orders.append(order)
            for arm in order:
                reset()
                with torch.inference_mode():
                    _, _, metrics = execute("port" if arm.startswith("port") else "final")
                local[arm].append(metrics)
        for arm in arms:
            observations[arm].append({
                "median": {key: statistics.median(v[key] for v in local[arm]) for key in local[arm][0]},
                "samples": local[arm],
            })
    medians = {
        arm: {key: statistics.median(w["median"][key] for w in observations[arm]) for key in observations[arm][0]["median"]}
        for arm in arms
    }
    aa = {
        prefix: max(medians[prefix+"_A"]["layer_ms"] / medians[prefix+"_B"]["layer_ms"],
                    medians[prefix+"_B"]["layer_ms"] / medians[prefix+"_A"]["layer_ms"]) - 1
        for prefix in ("port", "final")
    }
    row = {
        "case": rec["name"], "lengths": rec["lengths"], "batch": batch,
        "checks": checks, "orders": orders, "observations": observations,
        "medians": medians, "aa_deviation": aa,
        "aa_pass": all(v <= .05 for v in aa.values()),
        "balanced_final": balanced,
    }
    rows.append(row)
    save()
    print("K3 LAYER", args.rep, rec["name"],
          "port", round(statistics.median(medians[a]["layer_ms"] for a in ("port_A","port_B")), 3),
          "final", round(statistics.median(medians[a]["layer_ms"] for a in ("final_A","final_B")), 3),
          "AA", {k: round(v, 4) for k, v in aa.items()}, flush=True)
result["complete"] = True
result["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
save()
