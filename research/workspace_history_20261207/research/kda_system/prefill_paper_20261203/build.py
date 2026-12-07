"""Build only the paper dispatch wrapper; reuse frozen prefill microkernels. Docker only."""
from pathlib import Path
import hashlib,json,os
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
NS="kda_paper_prefill";NAME=NS+"_20261203"
source=HERE/"parent_graph.cpp"
assert sha(source)=="79bfcb8c597bfd7257c1d2b71fc7f4a0cab59a501d2bcd53b9ec67d259f85985"
text=source.read_text().replace("kda_three_step",NS).replace("variant<=3","variant<=4").replace("core_variant<=3","core_variant<=4")
needle='''  } else {
    name="kda_head_reuse::prefill";'''
assert text.count(needle)==1
text=text.replace(needle,'''  } else if(variant==4) {
    name="kda_cw64::prefill";
    args={q,k,v,gate_or_prefix,beta,state,idx,cu,int64_t(64),
          int64_t(1),int64_t(1),int64_t(0),int64_t(1),int64_t(0),true,int64_t(0)};
  } else {
    name="kda_head_reuse::prefill";''')
build=ROOT/".cache/torch_extensions"/NAME;build.mkdir(parents=True,exist_ok=True)
generated=build/(NAME+".cpp");generated.write_text(text)
os.environ["MAX_JOBS"]="4"
from torch.utils.cpp_extension import load
flags=["-O3","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"]
binary=load(name=NAME,sources=[str(generated)],build_directory=str(build),
 extra_cflags=flags,extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
deps={name:sha(ROOT/path) for name,path in {
 "three_step":".cache/torch_extensions/kda_three_step_20261202/kda_three_step_20261202.so",
 "head_reuse":".cache/torch_extensions/kda_head_reuse_20261202/kda_head_reuse_20261202.so",
 "cw64":".cache/torch_extensions/kda_state_io_cw_20261202/kda_state_io_cw_20261202.so",
 "gpu_v7":".cache/torch_extensions/kda_gpu_port_v7_20261201/kda_gpu_port_v7.so"}.items()}
receipt={"complete":True,"parent_sha256":sha(source),"generated_sha256":sha(generated),
 "binary_sha256":sha(binary),"builder_sha256":sha(__file__),"flags":flags,"dependency_binaries":deps,
 "changes":["new namespace","additional S64 dispatch only; no microkernel changes"]}
(build/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
dest=HERE/"generated";dest.mkdir(exist_ok=True)
(dest/"graph.cpp").write_text(text);(dest/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("PAPER_BUILD_COMPLETE",receipt,flush=True)
