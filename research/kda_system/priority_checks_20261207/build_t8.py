"""Build the optional old-T8 serving graph; frozen native implementations."""
from pathlib import Path
import hashlib,json,os
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent;CLEAN=HERE.parent/"paper_clean_20261207"
ROOT=Path("/workspace");os.environ["MAX_JOBS"]="4"
from torch.utils.cpp_extension import load
name="kda_paper_t8_20261207";dest=ROOT/".cache/torch_extensions"/name;dest.mkdir(parents=True,exist_ok=True)
flags=["-O3","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"]
binary=load(name=name,sources=[str(HERE/"t8_graph.cpp")],build_directory=str(dest),extra_cflags=flags,
 extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
result={"complete":True,"source":str(HERE/"t8_graph.cpp"),"source_sha256":sha(HERE/"t8_graph.cpp"),
 "binary":str(binary),"binary_sha256":sha(binary),"builder_sha256":sha(__file__),"flags":flags,
 "original_native_receipt":json.loads((CLEAN/"build_receipt.json").read_text()),
 "scope":"Same public graph and frozen S3; T8 variant7 invokes current head_reuse pv2/W8/scope0/prep_mode0. Per-team, not global barrier."}
(HERE/"t8_build_receipt.json").write_text(json.dumps(result,indent=2)+"\n")
print("PRIORITY_T8_BUILD_COMPLETE",result["binary_sha256"],flush=True)
