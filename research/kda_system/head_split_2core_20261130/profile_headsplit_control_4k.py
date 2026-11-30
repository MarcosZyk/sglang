"""Observer-only paired phase profile of A3B 4K one/two-owner KDA core."""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import random
import resource
import statistics
import sys
import time

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
HERE = Path(__file__).resolve().parent
TRACE = ROOT / "reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
OUT = ROOT / "reports/kda_system/head_split_2core_20261130/profile_control"
OUT.mkdir(parents=True, exist_ok=True)
parser = argparse.ArgumentParser()
parser.add_argument("--rep", required=True, type=int)
args = parser.parse_args()
DEST = OUT / f"phase_rep{args.rep}.json"
assert not DEST.exists(), DEST

sys.path.insert(0, str(ROOT / "research/kda_system"))
from balanced_affinity import configure, verify
cpus = configure(64)
import torch
torch.set_grad_enabled(False)
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
normal_base = ROOT / ".cache/torch_extensions/kda_cache_vecnorm_20261201/kda_cache_vecnorm.so"
normal_split = ROOT / ".cache/torch_extensions/kda_headsplit_tuned_20261130/kda_headsplit_tuned.so"
profile_so = ROOT / ".cache/torch_extensions/kda_headsplit_profile_20261201/kda_headsplit_profile.so"
pool_so = ROOT / ".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so"
for binary in (normal_base, normal_split, profile_so):
    torch.ops.load_library(str(binary))
spec = importlib.util.spec_from_file_location("cpu_activation_pool_20261129", pool_so)
pool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pool)
assert pool.install(1 << 20, 512 << 20)
raw = torch.load(TRACE, weights_only=True)
q, k, v = [raw[name].contiguous() for name in ("q", "k", "v")]
g = raw["g"].float().contiguous()
beta = raw["beta"].float().contiguous()
T, H, D = q.shape
assert (T, H, D) == (4096, 32, 128)
idx = torch.tensor([0], dtype=torch.int32)
cu = torch.tensor([0, T], dtype=torch.int32)
state = torch.empty((1, H, D, D), dtype=torch.float32)
initial = torch.zeros_like(state)
assert pool.reserve(q.numel() * q.element_size(), 6)
pool.activate()

BASE_PHASES = (
    "scratch_construct", "scratch_clear", "qk_norm_gate", "incoming_operand",
    "state_pack", "incoming_gemm", "coefficients", "triangular_solve",
    "readout_delta_pack_gemm", "output_store", "delta_pack",
    "state_decay", "outgoing_gemm", "weighted_key",
)
SPLIT_PHASES = (
    "scratch_construct", "qk_norm_gate", "incoming_operand", "coefficients_and_bf16",
    "weighted_key", "state_pack", "incoming_gemm", "triangular_solve",
    "readout_delta_pack_gemm", "output_store", "delta_pack",
    "state_decay", "outgoing_gemm", "unused",
)
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def call(arm, profiled):
    if arm == "base":
        if profiled:
            return torch.ops.kda_headsplit_profile.reference(
                q, k, v, g, beta, state, idx, cu, 32, 7, 447)[0]
        return torch.ops.kda_cache_vecnorm.reference(
            q, k, v, g, beta, state, idx, cu, 32, 7, 447)[0]
    rows = 128 if arm == "control" else 64
    if profiled:
        return torch.ops.kda_headsplit_profile.split_head(
            q, k, v, g, beta, state, idx, cu, 32, rows)[0]
    return torch.ops.kda_headsplit_tuned.split_head(
        q, k, v, g, beta, state, idx, cu, 32, rows)[0]
def check_equal(actual, expected):
    return dict(bitwise=bool(torch.equal(actual, expected)),
                max_abs=float((actual.float()-expected.float()).abs().max()))
validation = {}
for case in ("zero", "continued"):
    if case == "continued":
        torch.manual_seed(1207)
        initial.copy_(torch.randn_like(initial).mul_(0.01))
    for arm in ("base", "control", "split"):
        state.copy_(initial)
        expected = call(arm, False).clone()
        expected_state = state.clone()
        state.copy_(initial)
        actual = call(arm, True)
        validation[f"{case}:{arm}"] = dict(
            output=check_equal(actual, expected),
            state=check_equal(state, expected_state))
        assert all(x["bitwise"] for x in validation[f"{case}:{arm}"].values())
    state.copy_(initial)
    ref = call("base", False).clone()
    ref_state = state.clone()
    state.copy_(initial)
    alt = call("split", False)
    validation[f"{case}:cross"] = dict(output=check_equal(alt, ref),
                                       state=check_equal(state, ref_state))
    assert all(x["bitwise"] for x in validation[f"{case}:cross"].values())
initial.zero_()

for arm in ("control", "split"):
    for _ in range(4):
        state.copy_(initial)
        call(arm, True)

def worker_record(row):
    names = BASE_PHASES if current_arm == "base" else SPLIT_PHASES
    return dict(task_lo=int(row[0]), task_hi=int(row[1]), cpu=int(row[2]),
                tid=int(row[3]), start_delay_ms=row[4]*1000,
                wall_ms=row[5]*1000, thread_cpu_ms=row[6]*1000,
                voluntary_switches=int(row[7]), involuntary_switches=int(row[8]),
                chunks=int(row[9]), phases_ms={
                    name: row[10+i]*1000 for i, name in enumerate(names)})
def sample(arm):
    global current_arm
    current_arm = arm
    state.copy_(initial)
    u0 = resource.getrusage(resource.RUSAGE_SELF)
    c0 = time.process_time_ns()
    w0 = time.perf_counter_ns()
    output = call(arm, True)
    w1 = time.perf_counter_ns()
    c1 = time.process_time_ns()
    u1 = resource.getrusage(resource.RUSAGE_SELF)
    raw_rows = torch.ops.kda_headsplit_profile.get_profile().tolist()
    active = [worker_record(row) for row in raw_rows if row[1] > row[0] and row[9] > 0]
    expected_chunks = (4096//32) * (32 if arm in ("base", "control") else 64)
    assert sum(row["chunks"] for row in active) == expected_chunks
    assert len(active) == (32 if arm in ("base", "control") else 64)
    crit = max(active, key=lambda row: row["start_delay_ms"]+row["wall_ms"])
    return dict(arm=arm, envelope_ms=(w1-w0)/1e6,
                process_cpu_ms=(c1-c0)/1e6,
                minor_faults=u1.ru_minflt-u0.ru_minflt,
                critical_tid=crit["tid"], critical_cpu=crit["cpu"],
                worker_thread_cpu_sum_ms=sum(row["thread_cpu_ms"] for row in active),
                worker_phase_sum_ms=sum(sum(row["phases_ms"].values()) for row in active),
                active_cpus=sorted({row["cpu"] for row in active}),
                workers=active)

rng = random.Random(20261201 + args.rep)
result = dict(complete=False, rep=args.rep,
              utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
              observer_only=True,
              workload=dict(model="trained A3B layer0 trace", B=1, T=4096, H=32,
                            D=128, chunk=32, threads=64, state="zero",
                            baseline="mode7/tune447", split="two 64-value owners per head"),
              phases=dict(base=BASE_PHASES, control=SPLIT_PHASES, split=SPLIT_PHASES),
              source_sha256=sha(__file__), trace_sha256=sha(TRACE),
              binaries_sha256={str(x.relative_to(ROOT)):sha(x)
                               for x in (normal_base, normal_split, profile_so, pool_so)},
              affinity=verify(64, cpus), validation=validation,
              pool_before=dict(pool.stats()), windows=[])
for window in range(10):
    order = ["control", "control", "split"]
    rng.shuffle(order)
    observations = [sample(arm) for arm in order]
    result["windows"].append(dict(index=window, order=order, calls=observations))
    print("PHASE_WINDOW", args.rep, window,
          *(f"{x['arm']}:{x['envelope_ms']:.3f}/{x['process_cpu_ms']:.1f}"
            for x in observations), flush=True)
    DEST.write_text(json.dumps(result, indent=2)+"\n")
pool.deactivate()
result["pool_after"] = dict(pool.stats())
result["last_affinity"] = verify(64, cpus)
result["complete"] = True
result["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
DEST.write_text(json.dumps(result, indent=2)+"\n")
print("PHASE_COMPLETE", DEST, flush=True)
