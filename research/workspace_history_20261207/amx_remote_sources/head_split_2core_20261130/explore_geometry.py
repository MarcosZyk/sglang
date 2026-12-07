"""A3B 4K exploratory 2-core/head value-row split on the current AMX binary."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import random
import resource
import statistics
import sys
import time

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
TRACE = ROOT / "reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
OUT = ROOT / "reports/kda_system/head_split_2core_20261130"
OUT.mkdir(parents=True, exist_ok=True)
p = argparse.ArgumentParser()
p.add_argument("--rep", required=True, type=int)
p.add_argument("--cores", required=True, type=int, choices=[32,64])
p.add_argument("--batch", required=True, type=int, choices=[1,2])
args = p.parse_args()
DEST = OUT / f"geometry_c{args.cores}_b{args.batch}_rep{args.rep}.json"
assert not DEST.exists(), DEST

sys.path.insert(0, str(ROOT / "research/kda_system"))
from balanced_affinity import configure, verify
cpus = configure(args.cores)
import torch
torch.set_grad_enabled(False)
torch.set_num_threads(args.cores)
torch.set_num_interop_threads(1)
affinity = verify(args.cores, cpus)
binary = ROOT / ".cache/torch_extensions/kda_cache_vecnorm_20261201/kda_cache_vecnorm.so"
pool_binary = ROOT / ".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so"
torch.ops.load_library(str(binary))
split_binary = ROOT / ".cache/torch_extensions/kda_headsplit_20261130/kda_headsplit.so"
torch.ops.load_library(str(split_binary))
tuned_binary = ROOT / ".cache/torch_extensions/kda_headsplit_tuned_20261130/kda_headsplit_tuned.so"
torch.ops.load_library(str(tuned_binary))
import importlib.util
spec = importlib.util.spec_from_file_location("cpu_activation_pool_20261129", pool_binary)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert module.install(1 << 20, 512 << 20)
raw = torch.load(TRACE, weights_only=True)
q, k, v = [raw[name].contiguous() for name in ("q", "k", "v")]
g = raw["g"].float().contiguous()
beta = raw["beta"].float().contiguous()
if args.batch == 2:
    q,k,v,g,beta = [torch.cat((x,x),dim=0).contiguous() for x in (q,k,v,g,beta)]
T, H, D = q.shape
assert (T, H, D) == (4096*args.batch, 32, 128)
idx = torch.arange(args.batch, dtype=torch.int32)
cu = torch.arange(args.batch+1, dtype=torch.int32)*4096
state = torch.empty((args.batch, H, D, D), dtype=torch.float32)
initial = torch.zeros_like(state)
assert module.reserve(q.numel() * q.element_size(), 6)
module.activate()

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def error(a, b):
    a, b = a.float(), b.float()
    return dict(nrms=float((a-b).square().mean().sqrt() / b.square().mean().sqrt().clamp_min(1e-12)),
                max_abs=float((a-b).abs().max()),
                finite=bool(torch.isfinite(a).all()))

def call(name):
    if name in ("baseline_A", "baseline_B"):
        return torch.ops.kda_cache_vecnorm.reference(q,k,v,g,beta,state,idx,cu,32,7,447)[0]
    if name.startswith("tuned_"):
        rows = int(name.split("_")[1])
        return torch.ops.kda_headsplit_tuned.split_head(q,k,v,g,beta,state,idx,cu,32,rows)[0]
    if name.startswith("split_"):
        rows = int(name.split("_")[1])
        return torch.ops.kda_headsplit.split_head(q,k,v,g,beta,state,idx,cu,32,rows)[0]
    w, rows = [int(s) for s in name.split("_")[1:]]
    return torch.ops.kda_cache_vecnorm.prefill_raw(q,k,v,g,beta,state,idx,cu,32,w,rows)[0]

arms = ("baseline_A","baseline_B","tuned_128","tuned_64")
validation = {}
for case in ("zero", "continued"):
    if case == "continued":
        torch.manual_seed(1207)
        initial.copy_(torch.randn_like(initial).mul_(0.01))
    state.copy_(initial)
    ref = call("baseline_A").clone()
    ref_state = state.clone()
    for name in arms:
        state.copy_(initial)
        out = call(name)
        validation[f"{case}:{name}"] = dict(output=error(out,ref),state=error(state,ref_state))
        assert all(x["finite"] and x["nrms"] < 0.03 for x in validation[f"{case}:{name}"].values()), (case,name,validation[f"{case}:{name}"])
    del ref, ref_state
initial.zero_()

for name in arms:
    for _ in range(3):
        state.copy_(initial)
        out = call(name)
        del out

rng = random.Random(571000 + args.rep)
records = {name: [] for name in arms}
orders = []
for _ in range(12):
    order = list(arms)
    rng.shuffle(order)
    orders.append(order)
    for name in order:
        state.copy_(initial)
        usage0 = resource.getrusage(resource.RUSAGE_SELF)
        cpu0 = time.process_time_ns()
        wall0 = time.perf_counter_ns()
        out = call(name)
        wall1 = time.perf_counter_ns()
        cpu1 = time.process_time_ns()
        usage1 = resource.getrusage(resource.RUSAGE_SELF)
        records[name].append(dict(wall_ms=(wall1-wall0)/1e6,cpu_ms=(cpu1-cpu0)/1e6,
                                  minor_faults=usage1.ru_minflt-usage0.ru_minflt))
        del out

result = dict(complete=True, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
              source_sha256=sha(__file__), binary_sha256=sha(binary), split_binary_sha256=sha(split_binary), tuned_binary_sha256=sha(tuned_binary), trace_sha256=sha(TRACE),
              affinity=affinity, workload=dict(T=T,H=H,D=D,batch=args.batch,cores=args.cores,chunk=32,initial="zero",
              note="Geometry boundary: B1/P32 or B2/P64. Tuned direct split duplicates Q/K preparation per value owner. Output activation pool is active."),
              validation=validation, orders=orders, measurements=records,
              medians={name:{key:statistics.median(row[key] for row in vals)
                             for key in ("wall_ms","cpu_ms","minor_faults")}
                       for name,vals in records.items()})
DEST.write_text(json.dumps(result,indent=2)+"\n")
print("COMPLETE",DEST)
for name, vals in result["medians"].items():
    print(name, vals, flush=True)
