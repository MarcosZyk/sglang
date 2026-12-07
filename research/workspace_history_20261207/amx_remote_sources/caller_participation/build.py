"""Build only the isolated caller-participating executor; never run KDA.

Docker CPU30 / MAX_JOBS=1. All frozen primary hashes are checked before/after.
"""
from pathlib import Path
import argparse, datetime, hashlib, json, os, subprocess

ROOT=Path("/workspace")
SRC=ROOT/"research/kda_system/caller_participation"
BUILD=ROOT/".cache/torch_extensions/kda_caller_probe_20261110"
OUT=ROOT/"reports/kda_system/caller_participation_20261110"
FROZEN={
 "research/kda_system/kda_flow.cpp":"c1a0aab3626bef61b04499cb774539de85c3495d06d13d043158bb3e5c986560",
 "research/kda_system/kda_flow_pool.inc":"0316142b4b9f7d20b9823b8cf24ad897bd56e77d390932897e63042d17eabb4c",
 ".cache/torch_extensions/kda_flow/kda_flow.so":"ba56825866c04afeba14ac641ead415640443a10934a26f33d2d48c611b3a597",
}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def check_frozen():
 for rel,expected in FROZEN.items():assert sha(ROOT/rel)==expected,rel
def decode_body(text,namespace):
 start=text.index("inline Result decode(",text.index("namespace "+namespace+" {"))
 end=text.index("\n} // namespace "+namespace,start)
 return text[start:end].strip()

def source_audit():
 old=(ROOT/"research/kda_system/kda_flow.cpp").read_text()
 new=(SRC/"kda_caller_pool.cpp").read_text()
 assert "TORCH_LIBRARY(kda_flow," not in new
 assert "namespace kda_flow" not in new
 original=decode_body(old,"kda_flow_decode")
 copied=decode_body(new,"kda_caller_decode_20261110")
 normalized=copied.replace("kda_caller_math_20261110::reference::","kda_flow_reference::")
 normalized=normalized.replace("::kda_caller_math_20261110::norm_row","::norm_row")
 normalized=normalized.replace("::kda_caller_math_20261110::ScopedFTZ","::ScopedFTZ")
 assert normalized==original,"copied KDA function math/validation/output changed"
 norm_old=old[old.index("inline void norm_row("):old.index("\ninline void pack_b")].strip()
 norm_new=new[new.index("inline void norm_row("):new.index("\ninline bool& executor_worker_context")].strip()
 assert norm_new==norm_old,"normalization changed"
 all_source=(SRC/"clone_all_pool.inc").read_text()
 normalized_all=all_source.replace("kda_caller_all_20261110","kda_flow_pool")
 normalized_all=normalized_all.replace("::kda_caller_math_20261110::ScopedFTZ","::ScopedFTZ")
 normalized_all=normalized_all.replace("return kda_caller_math_20261110::executor_worker_context();","static thread_local bool value = false; return value;")
 normalized_all=normalized_all.replace("return kda_caller_math_20261110::executor_caller_dispatching();","static thread_local bool value = false; return value;")
 normalized_all=normalized_all.replace("return kda_caller_math_20261110::common_dispatch_mutex();","static std::mutex mutex; return mutex;")
 assert normalized_all==(ROOT/"research/kda_system/kda_flow_pool.inc").read_text(),"all-worker clone changed beyond isolation"
 return dict(decoder_math_validation_output_source_equal=True,normalization_source_equal=True,
             all_worker_clone_isolation_only=True,
             canonical_decode_source_sha256=hashlib.sha256(original.encode()).hexdigest())

def main():
 p=argparse.ArgumentParser();p.add_argument("--source-audit-only",action="store_true");a=p.parse_args()
 assert Path("/.dockerenv").exists()
 check_frozen();audit=source_audit()
 if a.source_audit_only:print(json.dumps(audit));return
 assert os.sched_getaffinity(0)=={30},"builder must run taskset CPU30 only"
 assert not os.environ.get("LD_PRELOAD"),"clear inherited preload"
 os.environ.update(MAX_JOBS="1",CXX="g++",OMP_NUM_THREADS="1",OMP_PROC_BIND="false")
 import torch
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 from torch.utils.cpp_extension import load
 BUILD.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
 flags=["-O3","-std=c++20","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"]
 load(name="kda_caller_probe_20261110",sources=[str(SRC/"kda_caller_pool.cpp")],
      build_directory=str(BUILD),extra_cflags=flags,extra_ldflags=["-fopenmp"],
      is_python_module=False,verbose=True)
 library=BUILD/"kda_caller_probe_20261110.so"
 symbols=subprocess.run(["nm","-DC",str(library)],capture_output=True,text=True,check=True).stdout
 assert all(name not in symbols for name in ["kda_flow_pool::","kda_flow_decode::","kda_flow_reference::"])
 check_frozen()
 hashes={str(path.relative_to(ROOT)):sha(path) for path in
         [SRC/"kda_caller_pool.cpp",SRC/"clone_all_pool.inc",SRC/"caller_part_pool.inc",Path(__file__),library]}
 record=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
             scope="Isolated library build/source audit only; no KDA validation or benchmark run",
             frozen_primary_unchanged=FROZEN,hashes=hashes,source_audit=audit,
             torch_version=torch.__version__,extra_cflags=flags,build_affinity=[30],
             max_jobs=1,private_custom_symbols=True,
             torch_op_namespace="kda_caller_probe_20261110")
 (OUT/"build.json").write_text(json.dumps(record,indent=2)+"\n")
 print(json.dumps(record))
if __name__=="__main__":main()
