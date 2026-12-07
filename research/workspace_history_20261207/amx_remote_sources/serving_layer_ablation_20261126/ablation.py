"""Fresh same-process complete KDA ablation for the selected A3B shapes."""
from pathlib import Path
import argparse, datetime, hashlib, json, os, random, statistics, sys, time
assert Path("/.dockerenv").exists()
assert not os.environ.get("LD_PRELOAD", "")
ROOT = Path("/workspace")
SYS = ROOT / "research/kda_system"
sys.path.insert(0, str(SYS / "gpu_parameter_tuning_20261112"))
import padded_common as common
parser = argparse.ArgumentParser()
parser.add_argument("--rep", type=int, required=True)
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()
torch, trace, environment, cpus = common.setup(64)
selected = json.loads((common.O / "SELECTED_PARAMETERS.json").read_text())
params = selected["parameters"]
assert environment["padded_binary"]["sha256"] == selected["binary_sha256"]
case_names = {"M_B1", "L_B1", "M_B4_ragged"}
cases = [c for c in common.CASES if c["name"] in case_names]
if args.smoke:
    cases = cases[:1]
outdir = ROOT / "reports/kda_system/serving_layer_ablation_20261126/ablation"
outdir.mkdir(parents=True, exist_ok=True)
output = outdir / (f"smoke_r{args.rep}.json" if args.smoke else f"worker_r{args.rep}.json")
assert not output.exists()
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
rows = []
result = {
    "complete": False, "rep": args.rep, "cores": 64, "rows": rows,
    "environment": environment, "selected_parameters": params,
    "source_sha256": sha(__file__),
    "scope": "Complete KDA prefill with identical trained A3B layer0 operands, output/state contract, 64 balanced cores, and fresh output allocation. C64 port to C64 owner isolates the combined dataflow change; C64 to C32 isolates chunk choice; high tuning bits delete row residency, coefficient reuse and direct BF16 production individually while preserving ordinary support.",
}
def save():
    p = output.with_suffix(".tmp")
    p.write_text(json.dumps(result, indent=2) + "\n")
    p.replace(output)
save()
rng = random.Random(261126 + args.rep)
for case in cases:
    w = common.workload(torch, trace, case["lengths"])
    positive = [n for n, slot in zip(w["lengths"], w["idx"].tolist()) if n > 0 and slot >= 0]
    balanced = bool(len(positive) * w["H"] > 64 and max(positive) >= 2 * min(positive))
    op = torch.ops.kda_cache.balanced if balanced else torch.ops.kda_cache.reference
    args0 = (*w["x"], w["state"], w["idx"], w["cu"])
    def call_arm(name):
        if name.startswith("port"):
            return torch.ops.kda_gpu_tuned_pad.core(*args0, params["chunk"], True, True,
                params["state_tile"], params["output_tile"], params["dot_n"], params["inverse_padding"])
        if name == "owner_C64":
            return op(*args0, 64, 7, 447)
        variant = {
            "final_A": 13, "final_B": 13, "base_owner": 0,
            "row_off": 12, "coefficient_off": 9, "direct_bf16_off": 5,
        }[name]
        return op(*args0, 32, 7, 31 + 32 * variant)
    arms = ["port_A", "port_B", "owner_C64", "base_owner",
            "row_off", "coefficient_off", "direct_bf16_off", "final_A", "final_B"]
    checks = {}
    common.reset(w)
    baseline = call_arm("port_A")
    ref_output = baseline[0].clone()
    ref_state = w["state"].clone()
    del baseline
    for arm in arms:
        common.reset(w)
        y = call_arm(arm)
        output_error = common.error(torch, y[0], ref_output)
        state_error = common.error(torch, w["state"], ref_state)
        assert y[1].data_ptr() == w["state"].data_ptr()
        assert all(z["finite"] and z["normalized_rms"] < .02 for z in (output_error, state_error)), (case["name"], arm, output_error, state_error)
        checks[arm] = {"output": output_error, "state": state_error}
        del y
    for arm in arms:
        common.reset(w)
        y = call_arm(arm)
        del y
    windows = 1 if args.smoke else 11
    trials = 1 if args.smoke else 4
    observations = {arm: [] for arm in arms}
    orders = []
    for win in range(windows):
        local = {arm: [] for arm in arms}
        for trial in range(trials):
            order = arms.copy()
            rng.shuffle(order)
            orders.append(order)
            for arm in order:
                common.reset(w)
                start = time.perf_counter_ns()
                y = call_arm(arm)
                stop = time.perf_counter_ns()
                del y
                local[arm].append((stop - start) / 1e6)
        for arm in arms:
            observations[arm].append({"median_ms": statistics.median(local[arm]), "samples_ms": local[arm]})
    medians = {arm: statistics.median(x["median_ms"] for x in observations[arm]) for arm in arms}
    aa = {
        k: max(medians[k+"_A"]/medians[k+"_B"], medians[k+"_B"]/medians[k+"_A"]) - 1
        for k in ("port", "final")
    }
    row = {
        "case": case["name"], "lengths": case["lengths"], "balanced": balanced,
        "checks": checks, "medians_ms": medians, "observations": observations,
        "orders": orders, "aa_deviation": aa, "aa_pass": all(x <= .05 for x in aa.values()),
    }
    rows.append(row)
    save()
    print("ABLATION", args.rep, case["name"], {k: round(v, 3) for k,v in medians.items()},
          "AA", {k: round(v, 4) for k,v in aa.items()}, flush=True)
result["complete"] = True
result["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
save()
