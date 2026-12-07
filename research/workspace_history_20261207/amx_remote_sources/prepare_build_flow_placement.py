"""Prepare/build an isolated whole-head placement64 prototype.

--prepare generates new private C++ and its source-equivalence receipt only.
--build compiles only that private source, under the shared pipeline lock.
This script never starts a model or KDA benchmark and never edits the primary.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re

ROOT = Path("/workspace")
OUT = ROOT / "reports/kda_system/flow_exploration_20261110"
PRIVATE = ROOT / "research/kda_system/placement64_20261110"
NAMESPACE = "kda_placement64_v1"
EXPECTED_PRIMARY_SHA256 = "c1a0aab3626bef61b04499cb774539de85c3495d06d13d043158bb3e5c986560"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def new_or_identical(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != content:
            raise RuntimeError("Do not overwrite different prepared evidence: " + str(path))
    else:
        path.write_text(content)


def prepare():
    assert Path("/.dockerenv").exists(), "Run only inside the benchmark Docker container"
    primary = ROOT / "research/kda_system/kda_flow.cpp"
    original = primary.read_text()
    if sha(primary) != EXPECTED_PRIMARY_SHA256:
        raise RuntimeError("Frozen primary source changed")
    plan = json.loads((OUT / "final_plan.json").read_text())
    for rel in ("research/kda_system/kda_flow.cpp", ".cache/torch_extensions/kda_flow/kda_flow.so"):
        if sha(ROOT / rel) != plan["hashes"][rel]:
            raise RuntimeError("Primary provenance mismatch: " + rel)
    marker = "// Experimental bridge specialization:"
    assert original.count(marker) == 1
    prefix = original[:original.index(marker)]
    assert prefix.count("namespace kda_flow_reference {") == 1
    old_signature = "const at::Tensor& cu,int64_t chunk,int64_t mode,int64_t tune){"
    new_signature = "const at::Tensor& cu,int64_t chunk,int64_t mode,int64_t tune,const at::Tensor& worker_to_bin){"
    # Exact unique scheduler prefix from kda_flow_reference::run.
    old_schedule = "  at::parallel_for(0,N*H,0,[&](int64_t lo,int64_t hi){\n   ScopedFTZ denormal_scope;"
    new_schedule = """  const int64_t* permutation = validate_permutation(worker_to_bin);
  const int64_t jobs = N*H, job_chunk = (jobs+63)/64;
  at::parallel_for(0,64,0,[&](int64_t worker_lo,int64_t worker_hi){
   TORCH_CHECK(omp_get_num_threads()==64 && omp_get_thread_num()==worker_lo && worker_hi==worker_lo+1,
               "placement requires unchanged full64 OpenMP callback ownership");
   const int64_t bin = permutation[worker_lo];
   const int64_t lo = bin*job_chunk;
   if(lo>=jobs)return; // Before FTZ and Scratch: empty bins allocate no KDA scratch.
   const int64_t hi = std::min(jobs,lo+job_chunk);
   ScopedFTZ denormal_scope;"""
    assert prefix.count(old_signature) == prefix.count(old_schedule) == 1
    changed = prefix.replace(old_signature, new_signature).replace(old_schedule, new_schedule)
    restored = changed.replace(new_schedule, old_schedule).replace(new_signature, old_signature)
    assert restored == prefix, "Any non-scheduler primary edit is rejected"
    math_marker = "   ScopedFTZ denormal_scope;"
    math_end = "\n  });\n  return {output,final};\n}"
    before_math = prefix[prefix.index(math_marker):prefix.index(math_end, prefix.index(math_marker))]
    after_math = changed[changed.index(math_marker):changed.index(math_end, changed.index(math_marker))]
    assert before_math == after_math, "Whole-head math/scratch/causal loop differs"
    # Put all includes outside the private namespace, retaining all definitions/macros.
    includes = re.findall(r"^#include [^\n]+$", prefix, flags=re.M)
    private_body = re.sub(r"^#include [^\n]+$", "", changed, flags=re.M)
    additional = ["#include <array>", "#include <unistd.h>", "#include <sys/syscall.h>"]
    preamble = "\n".join(dict.fromkeys(includes + additional)) + "\n"
    guard = """
inline const int64_t* validate_permutation(const at::Tensor& worker_to_bin){
 TORCH_CHECK(!at::in_parallel_region() && at::get_num_threads()==64,
             "placement64 requires non-nested unchanged global64 team");
 TORCH_CHECK(worker_to_bin.device().is_cpu() && worker_to_bin.scalar_type()==at::kLong &&
             worker_to_bin.dim()==1 && worker_to_bin.numel()==64 && worker_to_bin.is_contiguous(),
             "worker_to_bin must be CPU contiguous int64[64]");
 const auto* mapping=worker_to_bin.data_ptr<int64_t>();std::array<bool,64> seen{};
 for(int i=0;i<64;++i){
  TORCH_CHECK(mapping[i]>=0 && mapping[i]<64 && !seen[mapping[i]], "worker_to_bin must be a bijection");
  seen[mapping[i]]=true;
 }
 return mapping;
}
"""
    wrapper = """
using Result=std::tuple<at::Tensor,at::Tensor>;
Result placement(const at::Tensor&q,const at::Tensor&k,const at::Tensor&v,const at::Tensor&g,
                 const at::Tensor&beta,const at::Tensor&states,const at::Tensor&indices,
                 const at::Tensor&cu,const at::Tensor&worker_to_bin){
 // One fixed public math path; private thread-local output mode defaults to0=zeros.
 return kda_flow_reference::run(q,k,v,g,beta,states,indices,cu,32,7,31,worker_to_bin);
}
at::Tensor assignment64(int64_t jobs,const at::Tensor&worker_to_bin){
 TORCH_CHECK(jobs>=0,"nonnegative job count");
 const int64_t* mapping=validate_permutation(worker_to_bin);
 auto result=at::zeros({64,9},at::TensorOptions().dtype(at::kLong).device(at::kCPU));
 auto* data=result.data_ptr<int64_t>();const int64_t step=(jobs+63)/64;
 at::parallel_for(0,64,0,[&](int64_t lo,int64_t hi){
  TORCH_CHECK(omp_get_num_threads()==64 && omp_get_thread_num()==lo && hi==lo+1,
              "assignment diagnostic requires actual64 OpenMP team");
  cpu_set_t mask;CPU_ZERO(&mask);
  TORCH_CHECK(sched_getaffinity(0,sizeof(mask),&mask)==0,"read existing worker mask");
  const int64_t bin=mapping[lo],begin=bin*step;auto* row=data+lo*9;
  row[0]=lo;row[1]=syscall(SYS_gettid);row[2]=sched_getcpu();row[3]=CPU_COUNT(&mask);
  row[4]=omp_get_num_threads();row[5]=bin;row[6]=std::min(jobs,begin);
  row[7]=std::min(jobs,begin+step);row[8]=begin<jobs?1:0;
 });
 return result;
}
at::Tensor mapping64(){
 auto identity=at::arange(64,at::TensorOptions().dtype(at::kLong).device(at::kCPU));
 return assignment64(64,identity);
}
"""
    registration = """
TORCH_LIBRARY(kda_placement64_v1,m){
 m.def("placement(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor indices, Tensor cu, Tensor worker_to_bin) -> (Tensor, Tensor(a!))");
 m.def("assignment64(int jobs, Tensor worker_to_bin) -> Tensor");
 m.def("mapping64() -> Tensor");
}
TORCH_LIBRARY_IMPL(kda_placement64_v1,CPU,m){
 m.impl("placement",kda_placement64_private::placement);
 m.impl("assignment64",kda_placement64_private::assignment64);
}
// No tensor-dispatch argument exists for mapping64; register it directly.
TORCH_LIBRARY_FRAGMENT(kda_placement64_v1,m){
 m.impl("mapping64",kda_placement64_private::mapping64);
}
"""
    generated = ("// Generated placement-only clone of frozen primary " + EXPECTED_PRIMARY_SHA256 +
                 "\n// Whole-head mathematical callback body is byte-identical; private namespace/op only.\n" +
                 preamble + "\nnamespace kda_placement64_private {\n" + guard +
                 private_body + wrapper + "\n} // namespace kda_placement64_private\n" + registration)
    cpp = PRIVATE / "kda_placement64.cpp"
    new_or_identical(cpp, generated)
    receipt = dict(prepared=True, compiled=False, measured=False,
                   namespace=NAMESPACE, generated_source=str(cpp.relative_to(ROOT)),
                   primary_source_sha256=sha(primary), primary_library_sha256=sha(ROOT/".cache/torch_extensions/kda_flow/kda_flow.so"),
                   primary_plan_sha256=sha(OUT/"final_plan.json"),
                   primary_prefix_sha256=hashlib.sha256(prefix.encode()).hexdigest(),
                   generated_source_sha256=sha(cpp), builder_source_sha256=sha(Path(__file__)),
                   exact_reverse_patch_recovers_primary_prefix=True,
                   whole_head_math_byte_identical=True,
                   whole_head_math_sha256=hashlib.sha256(before_math.encode()).hexdigest(),
                   copied_primary_prefix_lines=len(prefix.splitlines()),
                   modified_unique_signature_occurrences=1, modified_unique_schedule_occurrences=1,
                   fixed_math={"chunk":32,"mode":7,"tune":31,"output_mode":0},
                   scheduler={"global_team":64,"launch_jobs":64,"original_bins":"ceil(N*H/64)",
                              "map":"caller-owned immutable inverse bin-to-actual-worker permutation",
                              "empty_bins_return_before_FTZ_and_scratch":True},
                   primary_sources_unchanged=True, scope="Source-equivalence preparation only; no build/model/benchmark")
    new_or_identical(OUT/"PLACEMENT64_SOURCE_EQUIVALENCE.json", json.dumps(receipt,indent=2)+"\n")
    return cpp, receipt


def build():
    import fcntl
    lock_path=ROOT/"reports/servegen_evaluation/.pipeline.lock"
    with lock_path.open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        cpp, prepared=prepare()
        target=ROOT/".cache/torch_extensions/kda_placement64_v1"
        if (target/"kda_placement64_v1.so").exists():
            raise FileExistsError("Do not overwrite an existing private binary")
        target.mkdir(parents=True,exist_ok=True)
        os.environ["MAX_JOBS"]="1"
        import torch
        torch.set_num_threads(1)
        from torch.utils.cpp_extension import load
        library=load(name=NAMESPACE,sources=[str(cpp)],build_directory=str(target),
                     extra_cflags=["-O3","-std=c++20","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"],
                     extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
        receipt=dict(complete=True,namespace=NAMESPACE,library=str(Path(library).relative_to(ROOT)),
                     library_sha256=sha(library),source_sha256=sha(cpp),
                     primary_source_sha256=sha(ROOT/"research/kda_system/kda_flow.cpp"),
                     primary_library_sha256=sha(ROOT/".cache/torch_extensions/kda_flow/kda_flow.so"),
                     builder_sha256=sha(Path(__file__)),prepared_receipt_sha256=sha(OUT/"PLACEMENT64_SOURCE_EQUIVALENCE.json"),
                     model_started=False,benchmark_started=False,global_settings_changed=False,
                     lock=str(lock_path.relative_to(ROOT)),scope="Private binary build only; no kernel performance result")
        new_or_identical(OUT/"PLACEMENT64_BUILD.json",json.dumps(receipt,indent=2)+"\n")
        return receipt


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare",action="store_true")
    modes.add_argument("--build",action="store_true")
    args=parser.parse_args()
    result=build() if args.build else prepare()[1]
    print(json.dumps(result,sort_keys=True))
