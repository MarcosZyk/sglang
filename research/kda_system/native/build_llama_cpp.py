"""Build the pinned external GGML CPU library and the benchmark adapter in Docker."""
from pathlib import Path
import hashlib,json,os,subprocess,sys
assert Path("/.dockerenv").exists(),"Use Docker"
P=Path(__file__).resolve().parent.parent
SRC=P/"build/external/llama.cpp/ggml"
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
adapter=OUT/"adapter";adapter.mkdir(exist_ok=True)
binary=load(name="kda_llama_cpp",sources=[str(P/"native/llama_cpp.cpp")],
    build_directory=str(adapter),extra_include_paths=[str(SRC/"include")],
    extra_cflags=["-O3","-march=native","-fopenmp"],
    extra_ldflags=["-L"+str(libdir),"-Wl,-rpath,"+str(libdir),"-lggml-cpu","-lggml-base","-fopenmp"],
    is_python_module=False,verbose=True)
manifest={"upstream_repository":"https://github.com/ggml-org/llama.cpp",
    "upstream_commit":"a1798caa4710c4e0a59bdad63f2e8aae69e1b65f","upstream_tag":"b13598",
    "source_archive_sha256":sha(P/"build/external/llama_ggml_source.tar"),
    "unmodified_upstream":True,"options":options,"torch_version":torch.__version__,
    "adapter_sha256":sha(P/"native/llama_cpp.cpp"),"binary_sha256":sha(binary),
    "libraries":{p.name:sha(p) for p in libdir.glob("libggml*.so")},
    "kernel_sha256":sha(SRC/"src/ggml-cpu/ops.cpp")}
(OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
print("LLAMA_CPP_BUILD_COMPLETE",flush=True)
