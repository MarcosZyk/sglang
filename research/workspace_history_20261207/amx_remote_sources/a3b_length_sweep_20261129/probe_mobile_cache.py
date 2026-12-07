from pathlib import Path
import json
import torch
from torch.utils.cpp_extension import load
assert Path("/.dockerenv").exists()
root=Path("/workspace")
build=root/".cache/torch_extensions/mobile_cache_probe_20261129"
build.mkdir(parents=True,exist_ok=True)
m=load(name="mobile_cache_probe_20261129",
       sources=[str(root/"research/kda_system/a3b_length_sweep_20261129/workspace_pool_probe.cpp")],
       build_directory=str(build), extra_cflags=["-O2"], verbose=False)
print(json.dumps({str(n): m.probe(n) for n in (8*1024*1024,48*1024*1024)}))
