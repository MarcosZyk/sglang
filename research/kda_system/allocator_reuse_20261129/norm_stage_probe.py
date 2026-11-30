"""Isolated ATen stages matching the prefill gated RMSNorm implementation."""
from pathlib import Path
import json
import random
import statistics as st
import sys
import time
import torch

assert Path("/.dockerenv").exists()
sys.path.insert(0, "/workspace/research/kda_system")
from balanced_affinity import configure
configure(64)
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
H, D = 32, 128
LENGTHS = (1536, 2048, 3072, 4096)
samples = {length: [] for length in LENGTHS}
tensors = {}
for length in LENGTHS:
    shape = (1,length,H,D)
    tensors[length] = (
        torch.randn(shape,dtype=torch.bfloat16),
        torch.randn(shape,dtype=torch.bfloat16),
        torch.empty(shape,dtype=torch.float32),
        torch.empty(shape,dtype=torch.float32),
        torch.empty((1,length,H,1),dtype=torch.float32),
        torch.empty(shape,dtype=torch.bfloat16),
        torch.randn((1,1,1,D),dtype=torch.float32),
    )

def run(length):
    core,gate,value,temporary,mean,out,weight=tensors[length]
    stamp=time.perf_counter_ns
    times={}
    start=stamp()
    value.copy_(core)
    times["copy_core"]=stamp()-start
    start=stamp()
    torch.mul(value,value,out=temporary)
    times["square"]=stamp()-start
    start=stamp()
    torch.mean(temporary,dim=-1,keepdim=True,out=mean)
    times["mean"]=stamp()-start
    start=stamp()
    mean.add_(1e-5).rsqrt_()
    times["rsqrt"]=stamp()-start
    start=stamp()
    value.mul_(mean)
    times["normalize"]=stamp()-start
    start=stamp()
    value.mul_(weight)
    times["weight"]=stamp()-start
    start=stamp()
    temporary.copy_(gate)
    times["copy_gate"]=stamp()-start
    start=stamp()
    temporary.sigmoid_()
    times["sigmoid"]=stamp()-start
    start=stamp()
    value.mul_(temporary)
    times["gate_mul"]=stamp()-start
    start=stamp()
    out.copy_(value)
    times["bf16_out"]=stamp()-start
    times["total"]=sum(times.values())
    return {k:v/1e6 for k,v in times.items()}

with torch.inference_mode():
    for _ in range(10):
        for length in LENGTHS: run(length)
    for rep in range(40):
        order=list(LENGTHS)
        random.Random(rep).shuffle(order)
        for length in order:
            samples[length].append(run(length))
summary={str(length):{key:st.median(x[key] for x in samples[length]) for key in samples[length][0]}
         for length in LENGTHS}
path=Path("/workspace/research/kda_system/allocator_reuse_20261129/results/norm_stage_probe.json")
path.write_text(json.dumps(summary,indent=2)+"\n")
for length,data in summary.items():
    print(length,{key:round(value,4) for key,value in data.items()})
