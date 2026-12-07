"""Build an opt-in graph using the existing budget policy1 for S1/S2."""
from pathlib import Path
import hashlib,json,os
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent;CLEAN=HERE.parent/"paper_clean_20261207";ROOT=Path("/workspace")
os.environ["MAX_JOBS"]="4"
from torch.utils.cpp_extension import load
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
original=json.loads((CLEAN/"build_receipt.json").read_text());assert sha(CLEAN/"graph.cpp")==original["source_sha256"]
name="kda_paper_balanced_20261207";build=ROOT/".cache/torch_extensions"/name;build.mkdir(parents=True,exist_ok=True)
flags=["-O3","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"]
binary=load(name=name,sources=[str(HERE/"balanced_graph.cpp")],build_directory=str(build),extra_cflags=flags,extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
result={"complete":True,"source":str(HERE/"balanced_graph.cpp"),"source_sha256":sha(HERE/"balanced_graph.cpp"),"binary":str(binary),"binary_sha256":sha(binary),
 "builder_sha256":sha(__file__),"flags":flags,"original_graph_sha256":original["source_sha256"],"original_native_receipt":original,
 "dispatch":{"S1":"kda_budget_team policy1 W1","S2":"kda_budget_team policy1 W8","G_S3_S64_Shared":"same frozen native calls as paper_clean"},
 "scope":"Uniform fixed head owners use tid directly, preserving the existing round-robin physical binding. All public graph stages and arithmetic remain the current implementation."}
(HERE/"balanced_build_receipt.json").write_text(json.dumps(result,indent=2)+"\n")
print("PRIORITY_BALANCED_BUILD_COMPLETE",result["binary_sha256"],flush=True)
