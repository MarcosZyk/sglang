"""Build isolated gate materializer, CPU30/MAX_JOBS1; never time operators."""
from pathlib import Path
import datetime,fcntl,hashlib,json,os,subprocess

ROOT=Path("/workspace")
SRC=ROOT/"research/kda_system/fused_gate_v2_20261110"
NAME="kda_fused_gate_probe_v2_20261110"
BUILD=ROOT/".cache/torch_extensions"/NAME
OUT=ROOT/"reports/kda_system/fused_gate_v2_20261110"
FROZEN={
 "research/kda_system/kda_flow.cpp":"c1a0aab3626bef61b04499cb774539de85c3495d06d13d043158bb3e5c986560",
 "research/kda_system/kda_flow_pool.inc":"0316142b4b9f7d20b9823b8cf24ad897bd56e77d390932897e63042d17eabb4c",
 ".cache/torch_extensions/kda_flow/kda_flow.so":"ba56825866c04afeba14ac641ead415640443a10934a26f33d2d48c611b3a597",
}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check():
 for rel,h in FROZEN.items():assert sha(ROOT/rel)==h,rel
def write_new(p,s):
 p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():assert p.read_text()==s,p
 else:p.write_text(s)
def main():
 assert Path("/.dockerenv").exists()
 assert os.sched_getaffinity(0)=={30} and not os.environ.get("LD_PRELOAD")
 check()
 lock=(ROOT/"reports/servegen_evaluation/.pipeline.lock").open("a+")
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not (BUILD/(NAME+".so")).exists(),"Do not overwrite a built candidate"
 os.environ.update(MAX_JOBS="1",CXX="g++",OMP_NUM_THREADS="1",OMP_PROC_BIND="false")
 import torch
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 from torch.utils.cpp_extension import load
 BUILD.mkdir(parents=True,exist_ok=True)
 flags=["-O3","-std=c++20","-march=native","-DCPU_CAPABILITY_AVX512",
        "-fopenmp","-ffp-contract=off","-fno-fast-math"]
 load(name=NAME,sources=[str(SRC/"kda_fused_gate.cpp")],build_directory=str(BUILD),
      extra_cflags=flags,extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
 library=BUILD/(NAME+".so")
 symbols=subprocess.run(["nm","-DC",str(library)],capture_output=True,text=True,check=True).stdout
 assert "kda_flow" not in symbols and "kda_caller" not in symbols
 check()
 paths=[SRC/"kda_fused_gate.cpp",Path(__file__),SRC/"validate.py",library]
 record=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
             hashes={str(p.relative_to(ROOT)):sha(p) for p in paths},
             extra_cflags=flags,torch_version=torch.__version__,build_affinity=[30],
             max_jobs=1,frozen_primary_unchanged=FROZEN,
             scope="Build only; independent raw gate output, no KDA or timing",
             supported=dict(heads=32,dimension=128,bound=-5,raw="BF16 nonnegative strides"))
 write_new(OUT/"build.json",json.dumps(record,indent=2)+"\n")
 print(json.dumps(record))
if __name__=="__main__":main()
