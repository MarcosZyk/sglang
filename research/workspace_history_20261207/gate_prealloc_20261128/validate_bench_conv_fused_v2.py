"""Validate and pair-time fused-convolution prefill against current direct path."""
from pathlib import Path
import datetime, hashlib, json, os, statistics, sys, time
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
sys.path.insert(0,str(ROOT/"research/kda_system"))
from balanced_affinity import configure,verify
cpus=configure(64)
import torch
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
affinity=verify(64,cpus)
torch.ops.load_library(str(ROOT/".cache/torch_extensions/kda_short_conv_20261127/kda_short_conv_20261127.so"))
torch.ops.load_library(str(ROOT/".cache/torch_extensions/kda_short_conv_fused_v2_20261128/kda_short_conv_fused_v2_20261128.so"))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def err(a,b):
    x=a.float(); y=b.float(); d=(x-y).abs()
    return dict(bitwise=bool(torch.equal(a,b)),
        mismatch=int((a.contiguous().view(torch.uint16)!=b.contiguous().view(torch.uint16)).sum()),
        max_abs=float(d.max()),
        nrms=float(d.square().mean().sqrt()/y.square().mean().sqrt().clamp_min(1e-12)))
def make(name,lengths,channels,width=4,padded=0,state_dtype=torch.bfloat16,prefix=None,bias=False,grain=1):
    tokens=sum(lengths)
    torch.manual_seed(20261128+tokens+channels+width)
    base=torch.randn((tokens,channels+padded),dtype=torch.bfloat16)
    x=base[:,:channels].T
    packed_weight=torch.randn((width,channels),dtype=torch.float32)*.02
    b=torch.randn(channels,dtype=torch.float32)*.01 if bias else torch.empty(0,dtype=torch.float32)
    state=torch.randn((len(lengths),channels,width-1),dtype=state_dtype)*.01
    idx=torch.arange(len(lengths),dtype=torch.int32)
    cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32)
    initial=torch.tensor(prefix if prefix is not None else [False]*len(lengths),dtype=torch.bool)
    return dict(name=name,lengths=lengths,channels=channels,width=width,padded=padded,
        state_dtype=str(state_dtype),grain=grain,x=x,packed_weight=packed_weight,bias=b,
        state=state,idx=idx,cu=cu,initial=initial)
def run(op,c,st):
    return op(c["x"],c["packed_weight"],c["bias"],st,c["initial"],c["idx"],c["cu"],c["grain"])
def one_case(c,measure=False):
    old= c["state"].clone(); new=c["state"].clone()
    reference=run(torch.ops.kda_short_conv.prefill,c,old)
    candidate=run(torch.ops.kda_short_conv_fused_v2.prefill,c,new)
    output=err(candidate,reference)
    state=err(new,old)
    assert state["bitwise"],(c["name"],state)
    assert output["nrms"]<.0005 and output["max_abs"]<.02,(c["name"],output)
    row=dict(name=c["name"],lengths=c["lengths"],channels=c["channels"],
        width=c["width"],padded=c["padded"],state_dtype=c["state_dtype"],
        grain=c["grain"],output=output,state=state)
    if measure:
        ops=dict(reference=torch.ops.kda_short_conv.prefill,candidate=torch.ops.kda_short_conv_fused_v2.prefill)
        for _ in range(3):
            for op in ops.values():
                st=c["state"].clone()
                run(op,c,st)
        samples={key:[] for key in ops}
        for i in range(12):
            order=("reference","candidate") if i%2==0 else ("candidate","reference")
            for key in order:
                st=c["state"].clone()
                t0=time.perf_counter_ns()
                out=run(ops[key],c,st)
                samples[key].append((time.perf_counter_ns()-t0)/1e6)
                del out
        med={key:statistics.median(v) for key,v in samples.items()}
        row["samples_ms"]=samples
        row["medians_ms"]=med
        row["median_ratio"]=med["reference"]/med["candidate"]
    return row
cases=[
    make("A3B_B1_1286",[1286],12288,padded=288,grain=1),
    make("K3_B1_1024",[1024],36864,state_dtype=torch.float32,grain=16),
    make("B2_prefix",[17,7],256,prefix=[True,False],bias=True,grain=1),
    make("W3",[19],384,width=3,grain=1),
]
rows=[one_case(c,measure=c["name"] in ("A3B_B1_1286","K3_B1_1024")) for c in cases]
out=ROOT/"reports/kda_system/gate_prealloc_20261128/fused_conv_v2"
out.mkdir(parents=True,exist_ok=True)
rec=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    method="Same-process alternating direct prefill operator; 3 warmups, 12 timings per method, state clone outside timer.",
    affinity=affinity,rows=rows,
    baseline_source_sha256=sha(ROOT/"research/kda_system/short_conv_20261127/direct_short_conv.cpp"),
    candidate_source_sha256=sha(ROOT/"research/kda_system/gate_prealloc_20261128/direct_short_conv_fused_v2.cpp"),
    candidate_binary_sha256=sha(ROOT/".cache/torch_extensions/kda_short_conv_fused_v2_20261128/kda_short_conv_fused_v2_20261128.so"),
    script_sha256=sha(__file__))
(out/"pilot.json").write_text(json.dumps(rec,indent=2)+"\n")
print("FUSED_CONV_PILOT_COMPLETE",[(r["name"],r["output"],r.get("medians_ms")) for r in rows],flush=True)
