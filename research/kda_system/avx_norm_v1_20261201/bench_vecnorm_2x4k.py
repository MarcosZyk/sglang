"""Controlled A3B 2x4K prefill-core comparison: frozen vs vector norm."""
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
LOCK = ROOT / "reports/servegen_evaluation/.pipeline.lock"
TRACE = ROOT / "reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
HERE = ROOT / "research/kda_system/avx_norm_v1_20261201"
parser = argparse.ArgumentParser()
parser.add_argument("--rep", type=int, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
assert 0 <= args.rep < 32
assert args.out.is_relative_to(ROOT / "reports/kda_system/avx_norm_v1_20261201")
args.out.mkdir(parents=True, exist_ok=True)
dest = args.out / f"vecnorm_2x4k_rep{args.rep}.json"
assert not dest.exists(), dest

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(obj):
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(dest)

def error(got, expected):
    a, b = got.double(), expected.double()
    diff = a - b
    scale = b.square().mean().sqrt().clamp_min(1e-12)
    return dict(bitwise=bool(torch.equal(got, expected)),
                finite=bool(torch.isfinite(got).all()),
                nrms=float(diff.square().mean().sqrt()/scale),
                max_abs=float(diff.abs().max()))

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
        "normal": cache / "kda_cache_20261111/kda_cache.so",
        "vector": cache / "kda_cache_vecnorm_20261201/kda_cache_vecnorm.so",
        "normal_profile": cache / "kda_cache_profile_20261111/kda_cache_profile.so",
        "vector_profile": cache / "kda_cache_vecnorm_profile_20261201/kda_cache_vecnorm_profile.so",
        "pool": cache / "cpu_activation_pool_20261129/cpu_activation_pool_20261129.so",
    }
    for name in ("normal", "vector", "normal_profile", "vector_profile"):
        torch.ops.load_library(str(binaries[name]))
    normal_source = ROOT / "research/kda_system/cache_tuning_20261111/kda_cache.cpp"
    normal_profile_source = normal_source.with_name("kda_cache_profile.cpp")
    assert normal_profile_source.read_text().replace("kda_cache_profile", "kda_cache") == normal_source.read_text()
    vector_source = cache / "kda_cache_vecnorm_20261201/kda_cache_vecnorm.cpp"
    vector_profile_source = cache / "kda_cache_vecnorm_profile_20261201/kda_cache_vecnorm_profile.cpp"
    assert vector_profile_source.read_text().replace("kda_cache_vecnorm_profile", "kda_cache_vecnorm") == vector_source.read_text()
    raw = torch.load(TRACE, weights_only=True)
    q, k, v = (raw[name].contiguous() for name in ("q", "k", "v"))
    g = raw["g"].float().contiguous()
    beta = raw["beta"].float().contiguous()
    assert q.shape == k.shape == v.shape == g.shape == (4096, 32, 128)
    assert beta.shape == (4096, 32)
    state = torch.zeros((1, 32, 128, 128), dtype=torch.float32)
    idx = torch.tensor([0], dtype=torch.int32)
    cu = torch.tensor([0, 4096], dtype=torch.int32)

    ops = {
        "normal": torch.ops.kda_cache.reference,
        "vector": torch.ops.kda_cache_vecnorm.reference,
        "normal_profile": torch.ops.kda_cache_profile.reference,
        "vector_profile": torch.ops.kda_cache_vecnorm_profile.reference,
    }
    def reset():
        state.zero_()
    def one(label):
        return ops[label](q,k,v,g,beta,state,idx,cu,32,7,447)[0]
    def twice(label, capture=False):
        a = one(label)
        if capture:
            a = a.clone()
        b = one(label)
        if capture:
            b = b.clone()
        return (a,b) if capture else None
    def captured(label):
        reset()
        a,b = twice(label, True)
        return (a,b,state.clone())

    expected = captured("normal")
    validation = {}
    for label in ("vector", "normal_profile", "vector_profile"):
        got = captured(label)
        checks = {name: error(g, e) for name,g,e in
                  zip(("first_output","second_output","state"), got, expected)}
        validation[label] = checks
        assert all(x["finite"] for x in checks.values()), (label,checks)
        if label == "normal_profile":
            assert all(x["bitwise"] for x in checks.values()), checks
        if label == "vector_profile":
            direct = captured("vector")
            checks2 = {name:error(g,e) for name,g,e in
                       zip(("first_output","second_output","state"), got, direct)}
            validation["vector_profile_vs_vector"] = checks2
            assert all(x["bitwise"] for x in checks2.values()), checks2
        if label == "vector":
            assert max(x["nrms"] for x in checks.values()) < 1e-3, checks

    spec = importlib.util.spec_from_file_location("cpu_activation_pool_20261129", binaries["pool"])
    pool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pool)
    assert pool.install(1<<20, 512<<20)
    output_bytes = q.numel()*q.element_size()
    pool.reserve(output_bytes, 4)
    pool.activate()
    record = dict(
        complete=False, rep=args.rep,
        started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        geometry=dict(T_per_forward=4096, forwards=2, H=32, D=128, C=32,
                      mode=7, tune=447, threads=64),
        input="trained A3B layer-0 4K trace repeated twice with persistent FP32 state",
        source_sha256=sha(HERE / "bench_vecnorm_2x4k.py"),
        trace_sha256=sha(TRACE),
        frozen_source_sha256=sha(normal_source),
        vector_generated_source_sha256=sha(vector_source),
        binaries_sha256={name:sha(path) for name,path in binaries.items()},
        affinity=verify(64,cpus), validation=validation,
        pool_before=dict(pool.stats()), windows=[], profile_windows=[],
    )
    save(record)
    rng = random.Random(20261201 + args.rep)
    arm_labels = ("normal_A", "vector_A", "normal_B", "vector_B")
    for window in range(11):
        order = list(arm_labels)
        rng.shuffle(order)
        samples = {}
        for label in order:
            arm = label.split("_")[0]
            for _ in range(2):
                reset()
                twice(arm)
            misses_before = pool.stats()["misses"]
            times=[]
            for _ in range(3):
                reset()
                t0=time.perf_counter_ns()
                twice(arm)
                times.append((time.perf_counter_ns()-t0)/1e6)
            assert pool.stats()["misses"] == misses_before
            samples[label] = dict(times_ms=times,median_ms=statistics.median(times))
        record["windows"].append(dict(index=window,order=order,samples=samples))
        save(record)
        print("VECNORM_WINDOW",args.rep,window,
              round(samples["normal_A"]["median_ms"],3),
              round(samples["vector_A"]["median_ms"],3),flush=True)

    profile_labels=("normal_profile","vector_profile")
    for window in range(7):
        order=list(profile_labels)
        rng.shuffle(order)
        arms={}
        for label in order:
            for _ in range(2):
                reset()
                twice(label)
            reset()
            calls=[]
            for forward in range(2):
                t0=time.perf_counter_ns()
                out=one(label)
                envelope_ms=(time.perf_counter_ns()-t0)/1e6
                rows=(torch.ops.kda_cache_profile.get_profile() if label=="normal_profile"
                      else torch.ops.kda_cache_vecnorm_profile.get_profile()).tolist()
                active=[r for r in rows if r[1]>r[0] and r[9]>0]
                assert len(active)==32 and sum(int(r[9]) for r in active)==4096
                critical=max(active,key=lambda r:r[4]+r[5])
                calls.append(dict(forward=forward,envelope_ms=envelope_ms,
                                  qk_gate_ms=float(critical[12])*1000,
                                  critical_wall_ms=float(critical[5])*1000,
                                  critical_cpu_ms=float(critical[6])*1000,
                                  critical_cpu_id=int(critical[2]),
                                  chunks=int(critical[9])))
                del out
            arms[label]=calls
        record["profile_windows"].append(dict(index=window,order=order,arms=arms))
        save(record)
    record["pool_after"]=dict(pool.stats())
    pool.deactivate()
    record["last_affinity"]=verify(64,cpus)
    record["complete"]=True
    record["finished_utc"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
    save(record)
    print("VECNORM_COMPLETE",args.rep,flush=True)
