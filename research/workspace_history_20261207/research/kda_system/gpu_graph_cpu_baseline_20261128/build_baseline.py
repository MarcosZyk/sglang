"""Build the one-entry GPU-dataflow CPU baseline inside Docker."""
from pathlib import Path
import hashlib, json, os
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
SOURCE=ROOT/"research/kda_system/gpu_graph_cpu_baseline_20261128/kda_gpu_graph_baseline.cpp"
BUILD=ROOT/".cache/torch_extensions/kda_gpu_graph_baseline_20261128"
BUILD.mkdir(parents=True,exist_ok=True)
os.environ["MAX_JOBS"]="4"
from torch.utils.cpp_extension import load
binary=load(name="kda_gpu_graph_baseline_20261128",sources=[str(SOURCE)],
    build_directory=str(BUILD),
    extra_cflags=["-O3","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"],
    extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
port=ROOT/"research/kda_system/gpu_naive_port_v5_20261111/kda_gpu_port_v5.cpp"
receipt=dict(complete=True,source=str(SOURCE.relative_to(ROOT)),source_sha256=sha(SOURCE),
    binary=str(Path(binary).relative_to(ROOT)),binary_sha256=sha(binary),
    gpu_flow_port_sha256=sha(port),chunk=64,port_op="kda_gpu_port_v5::core",
    flags=["-O3","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"])
(BUILD/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("KDA_GPU_GRAPH_BASELINE_BUILD_COMPLETE",json.dumps(receipt),flush=True)
