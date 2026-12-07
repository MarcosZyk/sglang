"""Apply scratch reuse fix and build a fresh isolated binary. Docker only."""
from pathlib import Path
import hashlib,json,os
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
HERE=Path(__file__).resolve().parent
OLD=HERE/"legacy_core" if (HERE/"legacy_core").exists() else ROOT/".cache/torch_extensions/kda_head_diagnostic_20261201"
INC=ROOT/"research/kda_system/cooperative_head_20261130/cooperative_head.inc"
OUT=ROOT/"reports/kda_system/intra_head_allocation_fix_20261202"
OUT.mkdir(parents=True,exist_ok=True)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def replace(s,a,b):
    assert s.count(a)==1,(a[:100],s.count(a))
    return s.replace(a,b)

def common(s,diagnostic=False):
    s=replace(s,"struct Workspace {", """#ifdef AMX_KDA_SCRATCH_AUDIT
std::atomic<int64_t> scratch_growths{0};
#endif
inline void scratch_grew(int64_t count=1) {
#ifdef AMX_KDA_SCRATCH_AUDIT
  scratch_growths.fetch_add(count,std::memory_order_relaxed);
#endif
}
struct Workspace {""")
    s=replace(s,"if(count>capacity) { buffers.reset(new Prepared[count]); capacity=count; }",
              "if(count>capacity) { buffers.reset(new Prepared[count]); capacity=count; scratch_grew(); }")
    s=replace(s,"thread_local Workspace reusable;","""// C is fixed. Keep one RowWork for each supported RV so alternating pv
// does not resize scratch or reinterpret stale leading dimensions.
struct WorkerScratch {
  kda_cache_vecnorm_prefill::PrepWork prep{C};
  std::array<std::unique_ptr<kda_cache_vecnorm_prefill::RowWork>,3> rows;
  Workspace private_prepared;
  WorkerScratch() { scratch_grew(4); }
  kda_cache_vecnorm_prefill::RowWork& row_work(int RV) {
    const int slot=RV==128?0:(RV==64?1:2);
    if(!rows[slot]) {
      rows[slot]=std::make_unique<kda_cache_vecnorm_prefill::RowWork>(C,RV);
      scratch_grew(6); // RowWork object plus its five vector buffers.
    }
    return *rows[slot];
  }
};
thread_local WorkerScratch reusable_worker;""")
    s=replace(s,"inline void prepare(Prepared& dst", """struct CallScratch {
  Workspace prepared;
  std::vector<int64_t> chunks;
  std::vector<int> cpus,domain,team_of,rank_of,order;
  std::unique_ptr<TeamBarrier[]> barriers;
  int barrier_capacity=0;
  template<class T> void resize(std::vector<T>& v,size_t count) {
    if(v.capacity()<count) { v.reserve(count); scratch_grew(); }
    v.resize(count);
  }
  void workers(int P,int pv,int scope) {
    resize(cpus,P);resize(domain,P);resize(team_of,P);resize(rank_of,P);resize(order,P);
    std::fill(cpus.begin(),cpus.end(),-1);
    std::fill(domain.begin(),domain.end(),-1);
    std::fill(team_of.begin(),team_of.end(),-1);
    std::fill(rank_of.begin(),rank_of.end(),-1);
    if(scope==0) {
      const int teams=P/pv;
      if(teams>barrier_capacity) {
        barriers.reset(new TeamBarrier[teams]);barrier_capacity=teams;scratch_grew();
      }
      // Previous call has left its synchronous OpenMP region before reset.
      for(int t=0;t<teams;++t) {
        barriers[t].arrived.store(0,std::memory_order_relaxed);
        barriers[t].generation.store(0,std::memory_order_relaxed);
      }
    }
  }
};
thread_local CallScratch reusable_call;

inline void prepare(Prepared& dst""")
    s=replace(s,"  std::vector<int64_t> chunks(N);","""  CallScratch local_call;
  CallScratch& call=reuse_workspace?reusable_call:local_call;
  call.resize(call.chunks,N);
  auto& chunks=call.chunks;""")
    s=replace(s,"""  Workspace local;
  Workspace& ws=reuse_workspace?reusable:local;
  if(prep_mode==0)ws.ensure(max_slots);
  std::vector<int> cpus(P,-1),domain(P,-1),team_of(P,-1),rank_of(P,-1),order(P);
  std::unique_ptr<TeamBarrier[]> barriers;
  if(scope==0)barriers.reset(new TeamBarrier[P/int(pv)]);""","""  auto& ws=call.prepared;
  if(prep_mode==0)ws.ensure(max_slots);
  call.workers(P,int(pv),int(scope));
  auto& cpus=call.cpus;auto& domain=call.domain;
  auto& team_of=call.team_of;auto& rank_of=call.rank_of;auto& order=call.order;
  auto& barriers=call.barriers;""")
    old="""    kda_cache_vecnorm_prefill::PrepWork prep(C);
    kda_cache_vecnorm_prefill::RowWork rows(C,RV);
    std::unique_ptr<Prepared> private_prep;
    if(prep_mode==1)private_prep=std::make_unique<Prepared>();"""
    if diagnostic:
        old+="""\n    std::unique_ptr<Prepared[]> private_window;
    if(prep_mode==2)private_window.reset(new Prepared[W]);"""
    s=replace(s,old,"""    std::unique_ptr<WorkerScratch> local_worker;
    if(!reuse_workspace)local_worker=std::make_unique<WorkerScratch>();
    WorkerScratch& scratch=reuse_workspace?reusable_worker:*local_worker;
    auto& prep=scratch.prep;
    auto& rows=scratch.row_work(RV);
    if(prep_mode!=0)scratch.private_prepared.ensure(prep_mode==1?1:W);
    Prepared* private_prep=scratch.private_prepared.data();
    Prepared* private_window=scratch.private_prepared.data();""")
    if not diagnostic:
        s=s.replace("(prep_mode==0||prep_mode==1)","(prep_mode>=0&&prep_mode<=2)")
        s=s.replace("(prep_mode==0||window==1)","(prep_mode!=1||window==1)")
        s=replace(s,"""        } else {
          for(int64_t first=0;first<total;first+=W) {""","""        } else if(prep_mode==2) {
          // Private window: duplicate preparation, then consume in time order.
          for(int64_t first=0;first<total;first+=W) {
            const int wc=int(std::min<int64_t>(W,total-first));
            for(int c=0;c<wc;++c) {
              const int64_t start=int64_t(cp[n])+(first+c)*C;
              const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
              const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
              prepare(private_window[c],prep,qp,kp,gp,bet,start,m,h,H,qs,qh,ks,kh);
              if(profile)prep_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            }
            for(int c=0;c<wc;++c) {
              const int64_t start=int64_t(cp[n])+(first+c)*C;
              const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
              const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
              consume(private_window[c],rows,op,state,vp,bet,start,m,h,rank*RV,RV,H,vs,vh);
              if(profile)consume_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            }
          }
        } else {
          for(int64_t first=0;first<total;first+=W) {""")
    s=replace(s,"// scope: 0=domain-paired team, 1=global. prep_mode: 0=shared, 1=replicated.",
              "// scope: 0=domain-paired team, 1=global. prep_mode: 0=shared, 1=private W1, 2=private window.")
    return s

original=(HERE/"cooperative_head_before.inc").read_text() if (HERE/"cooperative_head_before.inc").exists() else INC.read_text()
assert hashlib.sha256(original.encode()).hexdigest()=="fb7153e496bbc77aafdbebc897ee7d60792aa42732fb73218c2d75eb576d9b47"
(HERE/"cooperative_head_before.inc").write_text(original)
fixed=common(original)
(HERE/"cooperative_head_reuse.inc").write_text(fixed)
# Candidate fix is applied only after the isolated validation/benchmark campaign.
# The generated diagnostic includes exactly the same reuse implementation.
source=common((OLD/"kda_head_diagnostic_20261201.cpp").read_text(),True)
source=source.replace("kda_head_diagnostic","kda_head_reuse")
source+="""
namespace kda_head_reuse {
int64_t scratch_growth_count() { return scratch_growths.load(std::memory_order_relaxed); }
}
TORCH_LIBRARY_FRAGMENT(kda_head_reuse,m) {
 m.def("scratch_growth_count() -> int");
 m.impl("scratch_growth_count",kda_head_reuse::scratch_growth_count);
}
"""
NAME="kda_head_reuse_20261202"
BUILD=ROOT/".cache/torch_extensions"/NAME
BUILD.mkdir(parents=True,exist_ok=True)
generated=BUILD/(NAME+".cpp")
generated.write_text(source)
(BUILD/"cache_helpers.inc").write_text((OLD/"cache_helpers.inc").read_text())
os.environ["MAX_JOBS"]="4"
from torch.utils.cpp_extension import load
flags=["-O3","-std=c++20","-march=native","-DCPU_CAPABILITY_AVX512","-DAMX_KDA_SCRATCH_AUDIT","-fopenmp"]
binary=load(name=NAME,sources=[str(generated)],build_directory=str(BUILD),
 extra_include_paths=[str(BUILD)],extra_cflags=flags,extra_ldflags=["-fopenmp"],
 is_python_module=False,verbose=True)
receipt={"original_candidate_sha256":hashlib.sha256(original.encode()).hexdigest(),"fixed_candidate_sha256":sha(HERE/"cooperative_head_reuse.inc"),
 "old_diagnostic_sha256":sha(OLD/"kda_head_diagnostic_20261201.cpp"),"generated_sha256":sha(generated),
 "binary_sha256":sha(binary),"builder_sha256":sha(__file__),"flags":flags,
 "changes":["persistent per-native-worker prep/row scratch","persistent private Prepared capacity",
 "uniform default-initialized Prepared storage","persistent caller metadata and team barriers",
 "retain brgemm_release and required per-chunk fills","test-only growth count"]}
(BUILD/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("REUSE_BUILD_COMPLETE",json.dumps(receipt),flush=True)
