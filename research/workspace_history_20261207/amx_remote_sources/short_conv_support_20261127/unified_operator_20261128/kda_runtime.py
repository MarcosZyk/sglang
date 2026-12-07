"""Fair process-local selection: tuned GPU-flow CPU port or final AMX KDA."""
from pathlib import Path
import hashlib, json, os, sys, time
import torch

ROOT = Path("/workspace")
sys.path.insert(0, str(ROOT / "research/kda_system/gpu_naive_port_v5_20261111"))
import sglang_runtime_v2 as shared

VARIANT = os.environ.get("AMX_KIMI_KDA_VARIANT", "baseline")
if VARIANT not in ("baseline", "optimized"):
    raise ValueError(VARIANT)
_affinity_checked = False
_loaded = False
_parameters = None

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load():
    global _loaded, _parameters
    if _loaded:
        return
    assert Path("/.dockerenv").exists()
    selected = json.loads((ROOT / "reports/kda_system/gpu_parameter_tuning_20261112/SELECTED_PARAMETERS.json").read_text())
    tuned = ROOT / ".cache/torch_extensions/kda_gpu_tuned_pad_20261112/kda_gpu_tuned_pad.so"
    final = ROOT / ".cache/torch_extensions/kda_cache_20261111/kda_cache.so"
    assert sha(tuned) == selected["binary_sha256"]
    assert sha(final) == "e2e8ee20ca64c0fc09f5bd1015ecaaf4ec628524fbf61529f513427e4cc31bee"
    shared.load()
    torch.ops.load_library(str(tuned))
    torch.ops.load_library(str(final))
    _parameters = selected["parameters"]
    _loaded = True

def check_serving_affinity():
    global _affinity_checked
    path = os.environ.get("AMX_KIMI_AFFINITY_PATH")
    if not path or _affinity_checked:
        return
    import ctypes
    requested = [int(c) for c in os.environ["SGLANG_CPU_OMP_THREADS_BIND"].split(",")]
    assert len(set(requested)) == len(requested)
    n = len(requested)
    lib = ctypes.CDLL("/workspace/.cache/affinity_probe/probe.so")
    def probe():
        cpus = (ctypes.c_int*n)()
        counts = (ctypes.c_int*n)()
        lib.probe(cpus, counts, ctypes.c_int(n))
        return dict(worker_cpus=list(cpus), worker_affinity_counts=list(counts), torch_threads=torch.get_num_threads())
    def valid(row):
        return sorted(row["worker_cpus"]) == sorted(requested) and all(c == 1 for c in row["worker_affinity_counts"]) and row["torch_threads"] == n
    before = probe()
    recovery = not valid(before)
    if recovery:
        os.sched_setaffinity(0, requested)
        torch.set_num_threads(n)
        torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str, requested)))
    after = probe() if recovery else before
    receipt = dict(complete=valid(after), pid=os.getpid(), requested=requested, **after,
                   recovery_applied=recovery, before_recovery=before,
                   scope="One-time in-scheduler binding check/recovery before warmup; excluded from request timing.")
    target = Path(path)
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(receipt, indent=2)+"\n")
    temp.replace(target)
    if not receipt["complete"]:
        raise RuntimeError("In-scheduler OpenMP affinity invalid: "+str(receipt))
    _affinity_checked = True

def execute(q, k, v, g, beta, *, states, indices, cu, A_log=None, dt_bias=None,
            lower_bound=None, beta_is_raw=False, scale=None, phase="prefill",
            implementation=None, **kwargs):
    shared.reject(kwargs)
    load()
    check_serving_affinity()
    start = time.perf_counter_ns()
    if q.device.type != "cpu" or q.ndim != 4 or q.shape[0] != 1 or q.shape[-1] != 128 or q.dtype != torch.bfloat16:
        raise ValueError("CPU BF16 [1,T,H,128] required")
    if k.shape != q.shape or v.shape != q.shape or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("QKV shape/dtype mismatch")
    if cu is None:
        raise ValueError("Explicit sequence boundaries required")
    if scale is not None and scale != 128**-.5:
        raise NotImplementedError("Default query scale only")
    if phase not in ("prefill", "decode"):
        raise ValueError(phase)
    T, H = q.shape[1:3]
    gate, b = shared.prepare(g, beta, T, H, A_log=A_log, dt_bias=dt_bias,
                             lower_bound=lower_bound, beta_is_raw=beta_is_raw)
    idx = indices.to(torch.int32).contiguous()
    boundaries = cu.to(torch.int32).contiguous()
    lengths = (boundaries[1:] - boundaries[:-1]).tolist()
    if phase == "decode" and any(x > 1 for x in lengths):
        raise NotImplementedError("One token per request in decode")
    prepared = time.perf_counter_ns()
    if VARIANT == "baseline":
        p = _parameters
        out, state = torch.ops.kda_gpu_tuned_pad.core(
            q[0], k[0], v[0], gate, b, states, idx, boundaries,
            p["chunk"], True, phase == "prefill", p["state_tile"],
            p["output_tile"], p["dot_n"], p["inverse_padding"])
    else:
        positive = [length for length, slot in zip(lengths, idx.tolist()) if length > 0 and slot >= 0]
        balanced = bool(phase == "prefill" and positive and len(positive)*H > torch.get_num_threads()
                        and max(positive) >= 2*min(positive))
        op = torch.ops.kda_cache.balanced if balanced else torch.ops.kda_cache.reference
        out, state = op(q[0], k[0], v[0], gate, b, states, idx, boundaries,
                        32, 7 if phase == "prefill" else 2, 447)
    ended = time.perf_counter_ns()
    assert state.data_ptr() == states.data_ptr()
    if os.environ.get("AMX_DIAG_CONTROL"):
        import full_revalidation_runtime
        full_revalidation_runtime.record_core(dict(
            actual_variant=VARIANT, tokens=T, heads=H, sequences=idx.numel(),
            preparation_ns=prepared-start, core_ns=ended-prepared))
    return out.unsqueeze(0)

def install():
    load()
    shared.execute = execute
    shared.install()
    # Current SGLang normal extend consumes a tensor. The legacy CPU shim
    # returns (tensor, None) for the optional snapshot interface.
    from sglang.srt.layers.attention.linear.kernels import kda_triton
    legacy_chunk = kda_triton.chunk_kda
    def normal_chunk(*args, **kwargs):
        output, snapshot = legacy_chunk(*args, **kwargs)
        assert snapshot is None
        return output
    kda_triton.chunk_kda = normal_chunk
