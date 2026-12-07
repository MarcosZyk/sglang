"""Build the guard-only reference and a separate observer with frozen flags."""
from pathlib import Path
import datetime,hashlib,json,os,sys
assert Path("/.dockerenv").exists() and not os.environ.get("LD_PRELOAD")
R=Path("/workspace");S=R/"research/kda_system/capacity_chunk_tuning_20261112";O=R/"reports/kda_system/capacity_chunk_tuning_20261112"
os.environ["MAX_JOBS"]="1"
import torch
torch.set_num_threads(1)
from torch.utils.cpp_extension import load
flags=["-O3","-std=c++20","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"]
for name in ["kda_gpu_capacity","kda_gpu_capacity_profile"]:
    B=R/".cache/torch_extensions"/(name+"_20261112");B.mkdir(parents=True,exist_ok=True)
    target=O/(name+"_BUILD.json");assert not target.exists()
    load(name=name,sources=[str(S/(name+".cpp"))],build_directory=str(B),extra_cflags=flags,extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
    files=[S/"make_source.py",S/(name+".cpp"),Path(__file__),B/(name+".so"),O/"SOURCE_DERIVATION.json"]
    rec={"complete":True,"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"flags":flags,"binary":str((B/(name+".so")).relative_to(R)),
         "torch_version":torch.__version__,"affinity":sorted(os.sched_getaffinity(0)),"hashes":{str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    target.write_text(json.dumps(rec,indent=2)+"\n");print("BUILT",name,rec["hashes"][str((B/(name+".so")).relative_to(R))],flush=True)
