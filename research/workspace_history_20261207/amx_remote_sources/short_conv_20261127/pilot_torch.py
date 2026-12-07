"""Pilot only: compare the existing FP32 grouped conv with a direct W=4 tensor path."""
from pathlib import Path
import random, statistics, sys, time
assert Path("/.dockerenv").exists()
sys.path.insert(0, "/workspace/research/kda_system")
from balanced_affinity import configure, verify
cpus = configure(64)
import torch
import torch.nn.functional as F
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
sys.path.insert(0, "/workspace/research/kda_system/kimi_cpu_plugin")
import fp32_conv
verify(64, cpus)
torch.manual_seed(20261127)
C, W = 12288, 4
cases = [
    ("A3B_B1", [1286]),
    ("A3B_B4_first_chunk", [1286, 1286, 1286, 238]),
    ("A3B_B4_ragged", [326, 624, 1286, 1860]),
]
def direct(x, weight_packed, states, initial, indices, starts):
    C, T = x.shape
    W = weight_packed.shape[0]
    result = torch.empty_like(x)
    starts = starts.tolist()
    for n, slot in enumerate(indices.tolist()):
        lo, hi = starts[n:n+2]
        cur = x[:, lo:hi].T.float()
        history = states[slot].T.float() if bool(initial[n]) else torch.zeros(W-1, C)
        extended = torch.cat((history, cur), 0)
        length = hi-lo
        out = extended[:length] * weight_packed[0]
        for j in range(1,W):
            out.addcmul_(extended[j:j+length], weight_packed[j])
        F.silu(out, inplace=True)
        result[:, lo:hi].copy_(out.to(x.dtype).T)
        states[slot].copy_(extended[-(W-1):].T.to(states.dtype))
    return result

for name, lengths in cases:
    T = sum(lengths)
    raw = (torch.randn(T, C, dtype=torch.float32) * .2).to(torch.bfloat16)
    x = raw.T
    w = torch.randn(C, W, dtype=torch.float32) * .1
    packed = w.T.contiguous()
    starts = torch.tensor([0] + [sum(lengths[:i]) for i in range(1,len(lengths)+1)],dtype=torch.int32)
    ids = torch.arange(len(lengths), dtype=torch.int32)
    initial = torch.tensor([False] * len(lengths))
    saved = torch.randn(len(lengths)+1,W-1,C,dtype=torch.bfloat16).transpose(-1,-2)
    times = {"reference": [], "direct": []}
    values = {}
    for trial in range(7):
        order = ["reference","direct"]
        random.Random(77+trial).shuffle(order)
        for variant in order:
            states = saved.clone()
            t0 = time.perf_counter_ns()
            if variant == "reference":
                out = fp32_conv.prefill(x,w,None,"silu",states,initial,ids,starts,lengths)
            else:
                out = direct(x,packed,states,initial,ids,starts)
            elapsed_ms = (time.perf_counter_ns()-t0)/1e6
            if trial >= 2:
                times[variant].append(elapsed_ms)
            if trial == 6:
                values[variant] = (out,states)
    ref, refstate = values["reference"]
    got, gotstate = values["direct"]
    diff = (ref.float()-got.float()).abs()
    print(name,dict(reference_ms=statistics.median(times["reference"]),
                    direct_ms=statistics.median(times["direct"]),
                    speedup=statistics.median(times["reference"])/statistics.median(times["direct"]),
                    max_abs=float(diff.max()),rmse=float(diff.square().mean().sqrt()),
                    state_exact=bool(torch.equal(refstate,gotstate))),flush=True)
