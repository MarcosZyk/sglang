"""Build isolated dispatch/clock wrapper. Frozen recurrence kernels unchanged."""
from pathlib import Path
import hashlib,json,os
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
NAME="kda_paper_clean_20261207"
build=ROOT/".cache/torch_extensions"/NAME;build.mkdir(parents=True,exist_ok=True)
os.environ["MAX_JOBS"]="2"
from torch.utils.cpp_extension import load
flags=["-O3","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"]
binary=load(name=NAME,sources=[str(HERE/"graph.cpp")],build_directory=str(build),
 extra_cflags=flags,extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
paths=["kda_head_reuse_20261202/kda_head_reuse_20261202.so",
"kda_state_io_cw_20261202/kda_state_io_cw_20261202.so",
"kda_gpu_port_v7_20261201/kda_gpu_port_v7.so",
"kda_budget_team_20261204/kda_budget_team_20261204.so",
"kda_decode_custom_20261202/kda_decode_custom_20261202.so"]
receipt={"complete":True,"source_sha256":sha(HERE/"graph.cpp"),"builder_sha256":sha(__file__),
"binary":str(binary),"binary_sha256":sha(binary),"flags":flags,
"dependencies":{x:sha(ROOT/".cache/torch_extensions"/x) for x in paths}}
(HERE/"build_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("CLEAN_BUILD_COMPLETE",flush=True)
