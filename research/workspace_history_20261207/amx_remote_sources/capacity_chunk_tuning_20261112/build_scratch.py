"""Build the separate scratch-allocation control; one build thread and CPU30."""
from capacity_common import *
import make_scratch_source
assert not os.environ.get("LD_PRELOAD") and sorted(os.sched_getaffinity(0))==[30]
os.environ["MAX_JOBS"]="1"
import torch
torch.set_num_threads(1)
from torch.utils.cpp_extension import load
name="kda_gpu_capacity_scratch";B=R/".cache/torch_extensions"/(name+"_20261112");B.mkdir(parents=True,exist_ok=True)
target=O/(name+"_BUILD.json");assert not target.exists()
flags=["-O3","-std=c++20","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"]
load(name=name,sources=[str(S/(name+".cpp"))],build_directory=str(B),extra_cflags=flags,extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
files=[S/"make_scratch_source.py",S/"build_scratch.py",S/(name+".cpp"),B/(name+".so"),O/"SCRATCH_DERIVATION.json"]
write(target,{"complete":True,"utc":utc(),"flags":flags,"binary":str((B/(name+".so")).relative_to(R)),"torch_version":torch.__version__,
              "affinity":sorted(os.sched_getaffinity(0)),"hashes":{str(p.relative_to(R)):sha(p) for p in files}})
print("BUILT SCRATCH",sha(B/(name+".so")),flush=True)
