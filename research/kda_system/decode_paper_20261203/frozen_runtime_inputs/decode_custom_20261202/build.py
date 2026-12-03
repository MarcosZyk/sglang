"""Build isolated decode extension; Docker only."""
from pathlib import Path
import os,json,hashlib
assert Path("/.dockerenv").exists()
import torch
from torch.utils.cpp_extension import load
HERE=Path(__file__).resolve().parent
NAME="kda_decode_custom_20261202"
dest=Path("/workspace/.cache/torch_extensions")/NAME
dest.mkdir(parents=True,exist_ok=True)
os.environ["MAX_JOBS"]="4"
flags=["-O3","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp","-ffp-contract=off"]
binary=load(name=NAME,sources=[str(HERE/"decode.cpp")],build_directory=str(dest),
 extra_cflags=flags,extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
receipt={"source_sha256":sha(HERE/"decode.cpp"),"build_sha256":sha(__file__),
 "binary_sha256":sha(binary),"flags":flags,"torch":torch.__version__}
(dest/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("BUILD_OK",receipt,flush=True)
