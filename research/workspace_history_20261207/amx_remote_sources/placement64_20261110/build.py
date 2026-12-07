"""Source-derived isolated placement clone; CPU30/MAX_JOBS1 build only."""
from pathlib import Path
import argparse,datetime,fcntl,hashlib,json,os,re,subprocess
ROOT=Path("/workspace")
SRC=ROOT/"research/kda_system/placement64_20261110"
OUT=ROOT/"reports/kda_system/placement64_20261110"
NAME="kda_placement_probe_20261110"
BUILD=ROOT/".cache/torch_extensions"/NAME
FROZEN={
"research/kda_system/kda_flow.cpp":"c1a0aab3626bef61b04499cb774539de85c3495d06d13d043158bb3e5c986560",
"research/kda_system/kda_flow_pool.inc":"0316142b4b9f7d20b9823b8cf24ad897bd56e77d390932897e63042d17eabb4c",
".cache/torch_extensions/kda_flow/kda_flow.so":"ba56825866c04afeba14ac641ead415640443a10934a26f33d2d48c611b3a597"}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write_new(p,s):
 p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():assert p.read_text()==s,p
 else:p.write_text(s)
def check():
 for rel,h in FROZEN.items():assert sha(ROOT/rel)==h,rel
def prepare():
 check();old=(ROOT/"research/kda_system/kda_flow.cpp").read_text()
 ns=old.index("namespace kda_flow_reference {")
 ending=old.index("\nat::Tensor reference_update(",ns)
 prefix=old[:ending]+"\n}\n"
 sig="const at::Tensor& cu,int64_t chunk,int64_t mode,int64_t tune){"
 newsig="const at::Tensor& cu,int64_t chunk,int64_t mode,int64_t tune,const at::Tensor& worker_to_bin){"
 schedule=" at::parallel_for(0,N*H,0,[&](int64_t lo,int64_t hi){\n  ScopedFTZ denormal_scope;"
 replacement=""" const int64_t* permutation=validate_permutation(worker_to_bin);
 const int64_t jobs=N*H,job_chunk=(jobs+63)/64;
 at::parallel_for(0,64,0,[&](int64_t worker_lo,int64_t worker_hi){
  TORCH_CHECK(omp_get_num_threads()==64 && omp_get_thread_num()==worker_lo && worker_hi==worker_lo+1,
              "placement requires unchanged actual64 callback ownership");
  const int64_t bin=permutation[worker_lo],lo=bin*job_chunk;
  if(lo>=jobs)return;
  const int64_t hi=std::min(jobs,lo+job_chunk);
  ScopedFTZ denormal_scope;"""
 assert prefix.count(sig)==prefix.count(schedule)==1
 changed=prefix.replace(sig,newsig).replace(schedule,replacement)
 assert changed.replace(replacement,schedule).replace(newsig,sig)==prefix
 math_start=prefix.index("  ScopedFTZ denormal_scope;",prefix.index("Result run(",ns))
 body=prefix[math_start:];newbody=changed[changed.index("  ScopedFTZ denormal_scope;",changed.index("Result run(",ns)):]
 assert body==newbody
 includes=re.findall(r"^#include [^\n]+$",prefix,re.M)
 preamble="\n".join(dict.fromkeys(includes+["#include <array>","#include <limits>","#include <unistd.h>","#include <sys/syscall.h>"]))+"\n"
 code=re.sub(r"^#include [^\n]+$","",changed,flags=re.M)
 guard="""
inline const int64_t* validate_permutation(const at::Tensor& inverse){
 TORCH_CHECK(!at::in_parallel_region() && at::get_num_threads()==64,
             "placement64 requires non-nested unchanged64 team");
 TORCH_CHECK(inverse.device().is_cpu() && inverse.scalar_type()==at::kLong &&
             inverse.dim()==1 && inverse.numel()==64 && inverse.is_contiguous(),
             "inverse mapping must be CPU contiguous int64[64]");
 const auto* p=inverse.data_ptr<int64_t>();std::array<bool,64> seen{};
 for(int i=0;i<64;++i){
  TORCH_CHECK(p[i]>=0 && p[i]<64 && !seen[p[i]],"inverse mapping must be a bijection");
  seen[p[i]]=true;
 }
 return p;
}
"""
 wrapper="""
using Result=std::tuple<at::Tensor,at::Tensor>;
Result run(const at::Tensor&q,const at::Tensor&k,const at::Tensor&v,const at::Tensor&g,
           const at::Tensor&beta,const at::Tensor&states,const at::Tensor&indices,
           const at::Tensor&cu,const at::Tensor&inverse){
 return kda_flow_reference::run(q,k,v,g,beta,states,indices,cu,32,7,31,inverse);
}
at::Tensor assignment64(int64_t jobs,const at::Tensor&inverse){
 TORCH_CHECK(jobs>=0 && jobs<=std::numeric_limits<int64_t>::max()-63,"valid job count");
 const int64_t* p=validate_permutation(inverse);
 auto result=at::empty({64,9},at::TensorOptions().dtype(at::kLong).device(at::kCPU));
 auto* data=result.data_ptr<int64_t>();const int64_t step=(jobs+63)/64;
 at::parallel_for(0,64,0,[&](int64_t lo,int64_t hi){
  TORCH_CHECK(omp_get_num_threads()==64 && omp_get_thread_num()==lo && hi==lo+1,
              "assignment diagnostic requires original64 team");
  cpu_set_t mask;CPU_ZERO(&mask);
  TORCH_CHECK(sched_getaffinity(0,sizeof(mask),&mask)==0,"read original worker mask");
  const int64_t bin=p[lo],begin=bin*step;auto* row=data+lo*9;
  row[0]=lo;row[1]=syscall(SYS_gettid);row[2]=sched_getcpu();row[3]=CPU_COUNT(&mask);
  row[4]=omp_get_num_threads();row[5]=bin;row[6]=std::min(jobs,begin);
  row[7]=std::min(jobs,begin+step);row[8]=begin<jobs;
 });
 return result;
}
at::Tensor mapping64(){
 auto inverse=at::arange(64,at::TensorOptions().dtype(at::kLong).device(at::kCPU));
 return assignment64(64,inverse);
}
"""
 registration="""
TORCH_LIBRARY(kda_placement_probe_20261110,m){
 m.def("run(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor indices, Tensor cu, Tensor inverse) -> (Tensor, Tensor(a!))");
 m.def("assignment64(int jobs, Tensor inverse) -> Tensor");
 m.def("mapping64() -> Tensor",kda_placement_private_20261110::mapping64);
}
TORCH_LIBRARY_IMPL(kda_placement_probe_20261110,CPU,m){
 m.impl("run",kda_placement_private_20261110::run);
 m.impl("assignment64",kda_placement_private_20261110::assignment64);
}
"""
 source=("// Source-derived placement-only clone; primary "+FROZEN["research/kda_system/kda_flow.cpp"]+
          "\n"+preamble+"\nnamespace kda_placement_private_20261110 {\n"+guard+code+wrapper+
          "\n} // namespace kda_placement_private_20261110\n"+registration)
 cpp=SRC/"kda_placement.cpp";write_new(cpp,source)
 audit=dict(complete=True,primary_source_sha256=sha(ROOT/"research/kda_system/kda_flow.cpp"),
       exact_reverse_patch_recovers_primary_prefix=True,whole_head_body_source_equal=True,
       whole_head_body_sha256=hashlib.sha256(body.encode()).hexdigest(),
       prefix_sha256=hashlib.sha256(prefix.encode()).hexdigest(),
       source_sha256=sha(cpp),fixed_math=dict(chunk=32,mode=7,tune=31,output_mode=0),
       transformation="Only mapping parameter and existing64-bin callback owner; identity/placement share one compiled body",
       no_primary_registration=True,all_symbols_private=True)
 write_new(OUT/"source_audit.json",json.dumps(audit,indent=2)+"\n")
 return cpp,audit
def main():
 p=argparse.ArgumentParser();p.add_argument("--prepare-only",action="store_true");a=p.parse_args()
 assert Path("/.dockerenv").exists() and os.sched_getaffinity(0)=={30}
 assert not os.environ.get("LD_PRELOAD")
 cpp,audit=prepare()
 if a.prepare_only:print(json.dumps(audit));return
 lock=(ROOT/"reports/servegen_evaluation/.pipeline.lock").open("a+")
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not (BUILD/(NAME+".so")).exists(),"Do not overwrite a built candidate"
 os.environ.update(MAX_JOBS="1",CXX="g++",OMP_NUM_THREADS="1",OMP_PROC_BIND="false")
 import torch
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 from torch.utils.cpp_extension import load
 BUILD.mkdir(parents=True,exist_ok=True)
 flags=["-O3","-std=c++20","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"]
 load(name=NAME,sources=[str(cpp)],build_directory=str(BUILD),extra_cflags=flags,
      extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
 library=BUILD/(NAME+".so")
 symbols=subprocess.run(["nm","-DC",str(library)],capture_output=True,text=True,check=True).stdout
 assert not re.search(r" [TWV] (kda_flow_reference::|kda_flow_pool::|kda_flow_decode::)",symbols)
 check()
 paths=[cpp,Path(__file__),library,ROOT/"research/kda_system/placement64_plan.py"]
 result=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
       source_audit=audit,hashes={str(p.relative_to(ROOT)):sha(p) for p in paths},
       frozen_primary_unchanged=FROZEN,build_cpu=30,max_jobs=1,extra_cflags=flags,
       namespace=NAME,scope="Isolated source/build only; no validation/timing",
       torch_version=torch.__version__)
 write_new(OUT/"build.json",json.dumps(result,indent=2)+"\n")
 print(json.dumps(result))
if __name__=="__main__":main()
