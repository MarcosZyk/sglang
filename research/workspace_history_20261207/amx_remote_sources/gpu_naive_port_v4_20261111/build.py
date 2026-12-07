from pathlib import Path
import datetime,hashlib,json,os
assert Path("/.dockerenv").exists()
R=Path("/workspace");S=R/"research/kda_system/gpu_naive_port_v4_20261111"
O=R/"reports/kda_system/gpu_naive_port_v4_20261111";O.mkdir(parents=True,exist_ok=True)
os.environ["MAX_JOBS"]="1"
import torch
torch.set_num_threads(1)
from torch.utils.cpp_extension import load
B=R/".cache/torch_extensions/kda_gpu_port_v4_20261111";B.mkdir(parents=True,exist_ok=True)
load(name="kda_gpu_port_v4",sources=[str(S/"kda_gpu_port_v4.cpp")],build_directory=str(B),
     extra_cflags=["-O3","-std=c++20","-march=native","-fopenmp"],
     extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
record=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            torch_version=torch.__version__,affinity=sorted(os.sched_getaffinity(0)),max_jobs=1,
            could_pack_bf16=torch.ops.kda_gpu_port_v4.could_pack(),
            hashes={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [S/"kda_gpu_port_v4.cpp",Path(__file__),B/"kda_gpu_port_v4.so"]},
            scope="New isolated GPU-structured CPU port; no existing sources/libraries changed")
record["baseline_version"]="v4_gpu_stages_stock_bf16_gemm_vector_reductions"
body=json.dumps(record,indent=2)+"\n"
(O/("build_"+record["hashes"][str((S/"kda_gpu_port_v4.cpp").relative_to(R))][:12]+".json")).write_text(body)
(O/"build.json").write_text(body)
print("GPU PORT BUILT",json.dumps(record),flush=True)
