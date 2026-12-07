"""Build the conditional whole-head thread cap as an independent extension."""
from pathlib import Path
import hashlib,json,os
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent;CLEAN=HERE.parent/"paper_clean_20261207"
original=CLEAN/"frozen_native/workspace/research/kda_system/decode_custom_20261202/decode.cpp"
source=(HERE/"decode_capped.cpp").read_text()
normalized=source.replace("kda_decode_capped_20261207","kda_decode_custom").replace("#include <ATen/Parallel.h>\n","").replace("#include <algorithm>\n","").replace(" num_threads(std::min<int64_t>(at::get_num_threads(), B*H))","")
assert normalized==original.read_text(),"Only namespace/header/thread-cap changes are allowed."
os.environ["MAX_JOBS"]="4"
from torch.utils.cpp_extension import load
name="kda_decode_capped_20261207";dest=Path("/workspace/.cache/torch_extensions")/name;dest.mkdir(parents=True,exist_ok=True)
flags=["-O3","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp","-ffp-contract=off"]
binary=load(name=name,sources=[str(HERE/"decode_capped.cpp")],build_directory=str(dest),extra_cflags=flags,
 extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
result={"complete":True,"source":str(HERE/"decode_capped.cpp"),"source_sha256":sha(HERE/"decode_capped.cpp"),
 "binary":str(binary),"binary_sha256":sha(binary),"flags":flags,"builder_sha256":sha(__file__),
 "original_source_sha256":sha(original),"clean_native_receipt":json.loads((CLEAN/"build_receipt.json").read_text()),
 "native_change":"mode2 only: num_threads(min(at::get_num_threads(),B*H)); identical arithmetic and caller-owned packed constants/buffers."}
(HERE/"capped_build_receipt.json").write_text(json.dumps(result,indent=2)+"\n")
print("PRIORITY_CAPPED_BUILD_COMPLETE",result["binary_sha256"],flush=True)
