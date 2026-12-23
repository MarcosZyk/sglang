"""Build the pinned external GGML CPU library and the benchmark adapter in Docker."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,tarfile
assert Path("/.dockerenv").exists(),"Use Docker"
P=Path(__file__).resolve().parent.parent
SRC=P/"build/external/llama.cpp/ggml"
parser=argparse.ArgumentParser()
parser.add_argument("--adapter-name",choices=("kda_llama_cpp","kda_llama_stack"),default="kda_llama_cpp")
a=parser.parse_args()
archive=P/"native/vendor/ggml/ggml-b13598.tar.gz"
assert hashlib.sha256(__import__("gzip").decompress(archive.read_bytes())).hexdigest()=="31526befe38a3ebd7250237086a4cb7fd0fcbe4b65acbf72c90c946d4d3fc93a"
# Retain the exact upstream subtree and its scheduler. No handwritten recurrence.
if not SRC.exists():
    SRC.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive) as tf:
        assert all(not m.name.startswith("/") and ".." not in Path(m.name).parts for m in tf)
        tf.extractall(SRC.parent)
assert hashlib.sha256((SRC/"src/ggml-cpu/ops.cpp").read_bytes()).hexdigest()=="32189d9b1242cc2dd504a983cedcf8845ec1567526062ded2ff61e88f439b7a8"
OUT=P/"build/native/llama_cpp"
OUT.mkdir(parents=True,exist_ok=True)
deps=P/"build/external/deps"
cmake=deps/"cmake/data/bin/cmake"
env=dict(os.environ,LD_PRELOAD="")
env["PATH"]="/opt/.venv/bin:"+env["PATH"]
options=["-DCMAKE_BUILD_TYPE=Release","-DBUILD_SHARED_LIBS=ON","-DGGML_OPENMP=ON",
    "-DGGML_NATIVE=ON","-DGGML_CUDA=OFF","-DGGML_METAL=OFF","-DGGML_BLAS=OFF",
    "-DGGML_BUILD_TESTS=OFF","-DGGML_BUILD_EXAMPLES=OFF","-DGGML_LLAMAFILE=OFF"]
driver=OUT/"driver";driver.mkdir(exist_ok=True)
(driver/"CMakeLists.txt").write_text('cmake_minimum_required(VERSION 3.14)\nproject(kda_external_ggml C CXX ASM)\nadd_subdirectory("'+str(SRC)+'" upstream)\n')
subprocess.run([str(cmake),"-S",str(driver),"-B",str(OUT/"ggml_driver"),*options],check=True,env=env)
subprocess.run([str(cmake),"--build",str(OUT/"ggml_driver"),"-j","4"],check=True,env=env)
os.environ["MAX_JOBS"]="2"
import torch
from torch.utils.cpp_extension import load
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
libdir=OUT/"ggml_driver/upstream/src"
adapter=OUT/("adapter" if a.adapter_name=="kda_llama_cpp" else "stack");adapter.mkdir(exist_ok=True)
binary=load(name=a.adapter_name,sources=[str(P/"native/llama_cpp.cpp")],
    build_directory=str(adapter),extra_include_paths=[str(SRC/"include")],
    extra_cflags=["-O3","-march=native","-fopenmp","-DKDA_LLAMA_NAMESPACE="+a.adapter_name],
    extra_ldflags=["-L"+str(libdir),"-Wl,-rpath,"+str(libdir),"-lggml-cpu","-lggml-base","-fopenmp"],
    is_python_module=False,verbose=True)
manifest={"upstream_repository":"https://github.com/ggml-org/llama.cpp",
    "upstream_commit":"a1798caa4710c4e0a59bdad63f2e8aae69e1b65f","upstream_tag":"b13598",
    "source_archive_sha256":"31526befe38a3ebd7250237086a4cb7fd0fcbe4b65acbf72c90c946d4d3fc93a",
    "unmodified_upstream":True,"options":options,"torch_version":torch.__version__,
    "adapter_sha256":sha(P/"native/llama_cpp.cpp"),"binary_sha256":sha(binary),
    "libraries":{p.name:sha(p) for p in libdir.glob("libggml*.so")},
    "kernel_sha256":sha(SRC/"src/ggml-cpu/ops.cpp")}
(OUT/("manifest.json" if a.adapter_name=="kda_llama_cpp" else "stack_manifest.json")).write_text(json.dumps(manifest,indent=2)+"\n")
print("LLAMA_CPP_BUILD_COMPLETE",flush=True)
